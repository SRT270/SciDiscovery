"""LangGraph orchestration of the five agents.

Topic -> literature_search -> pdf_processing -> rag_indexing -> literature_analysis
      -> hypothesis_generation -> hypothesis_approval (human-in-the-loop interrupt)
      -> [per approved hypothesis]
           experiment_design -> code_generation -> sandbox_execution
              -(failure, retries left)-> auto_debug -> sandbox_execution
           -> statistical_evaluation -> critic_review
              -(revise, budget left)-> code_generation
      -> synthesis -> END

State is checkpointed to SQLite after every node (thread_id = run_id), so a run
paused for approval survives API restarts and resumes exactly where it stopped.
"""
from __future__ import annotations

import functools
import logging
import sqlite3
import threading
import traceback
from typing import Callable

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from ..agents import CodeExecutor, Critic, HypothesisGenerator, LiteratureReviewer, Synthesizer
from ..llm.base import LLMError, LLMUnavailable
from ..services import Services
from .state import ResearchState

log = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "sources": ["arxiv", "pubmed"],
    "max_papers": 10,
    "download_pdfs": True,
    "max_pdfs": 5,
    "analyze_figures": True,
    "max_figures": 10,
    "max_figures_per_paper": 4,
    "n_hypotheses": 4,
    "auto_approve": False,
    "max_experiments": 1,
    "max_debug_retries": 3,
    "max_revisions": 1,
}

NODE_AGENT = {
    "literature_search": "literature_reviewer", "pdf_processing": "literature_reviewer",
    "rag_indexing": "literature_reviewer", "literature_analysis": "literature_reviewer",
    "hypothesis_generation": "hypothesis_generator", "hypothesis_approval": "human",
    "experiment_design": "code_executor", "code_generation": "code_executor",
    "sandbox_execution": "code_executor", "auto_debug": "code_executor",
    "statistical_evaluation": "critic", "critic_review": "critic", "synthesis": "synthesis",
}


def build_graph(svc: Services) -> StateGraph:
    db = svc.db

    def node(name: str):
        """Decorator: event logging, live status, and error capture for every node."""
        def deco(fn: Callable[[ResearchState], dict]):
            @functools.wraps(fn)
            def wrapper(state: ResearchState) -> dict:
                run_id = state["run_id"]
                db.update_run(run_id, current_node=name, status="running")
                ev = db.start_event(run_id, NODE_AGENT[name], name)
                try:
                    out = fn(state) or {}
                    msg = out.pop("_msg", "")
                    db.end_event(ev, "completed", msg)
                    return out
                except GraphInterrupt:
                    db.end_event(ev, "waiting", "awaiting human approval")
                    raise
                except LLMUnavailable as e:
                    db.end_event(ev, "failed", f"LLM unavailable: {e}")
                    return {"errors": [f"{name}: LLM unavailable - {e}"], "llm_available": False}
                except Exception as e:
                    log.error("node %s failed: %s\n%s", name, e, traceback.format_exc())
                    db.end_event(ev, "failed", f"{type(e).__name__}: {e}"[:500])
                    return {"errors": [f"{name}: {type(e).__name__}: {e}"], "_halt": True}
            return wrapper
        return deco

    P = lambda s: {**DEFAULT_PARAMS, **(s.get("params") or {})}  # noqa: E731

    # ------------------------------------------------------------ literature
    @node("literature_search")
    def literature_search(s):
        papers, errs = LiteratureReviewer(svc, s["run_id"]).search(s["topic"], P(s))
        if not papers:
            return {"papers": [], "errors": errs + ["no papers found"], "_halt": True}
        return {"papers": papers, "errors": errs, "_msg": f"{len(papers)} papers retrieved",
                "llm_available": svc.llm(s["run_id"]).available}

    @node("pdf_processing")
    def pdf_processing(s):
        papers, errs = LiteratureReviewer(svc, s["run_id"]).process_pdfs(s["papers"], P(s))
        n = sum(1 for p in papers if p.get("pdf_path"))
        nf = len(db.get_figures(s["run_id"]))
        return {"papers": papers, "errors": errs, "_msg": f"{n} PDFs extracted, {nf} figures/tables"}

    @node("rag_indexing")
    def rag_indexing(s):
        n = LiteratureReviewer(svc, s["run_id"]).index(s["papers"])
        return {"_msg": f"{n} passages embedded into ChromaDB"}

    @node("literature_analysis")
    def literature_analysis(s):
        papers, summary, gaps, errs = LiteratureReviewer(svc, s["run_id"]).analyze(s["topic"], s["papers"])
        db.update_run(s["run_id"], gaps=gaps, literature_summary=summary)
        return {"papers": papers, "literature_summary": summary, "gaps": gaps, "errors": errs,
                "_msg": f"{len(gaps)} research gaps identified"}

    # ------------------------------------------------------------ hypotheses
    @node("hypothesis_generation")
    def hypothesis_generation(s):
        hyps, errs = HypothesisGenerator(svc, s["run_id"]).generate(
            s["topic"], s["papers"], s.get("gaps", []), n=int(P(s)["n_hypotheses"]))
        return {"hypotheses": hyps, "errors": errs, "_msg": f"{len(hyps)} hypotheses generated and ranked"}

    @node("hypothesis_approval")
    def hypothesis_approval(s):
        p = P(s)
        hyps = s.get("hypotheses", [])
        k = int(p["max_experiments"])
        if p.get("auto_approve"):
            approved = [h["id"] for h in hyps[:k]]
            how = "auto-approved top-ranked"
        else:
            db.update_run(s["run_id"], status="awaiting_approval", current_node="hypothesis_approval")
            decision = interrupt({"type": "hypothesis_approval", "hypothesis_ids": [h["id"] for h in hyps],
                                  "max_experiments": k})
            approved = [i for i in (decision or {}).get("approved_ids", []) if any(h["id"] == i for h in hyps)]
            how = "approved by user"
        for h in hyps:
            h["approved"] = h["id"] in approved
        db.set_approved(s["run_id"], approved)
        return {"approved_ids": approved, "hypotheses": hyps, "queue_index": 0, "outcomes": [],
                "_msg": f"{how}: {', '.join(approved) or 'none'}"}

    # ------------------------------------------------------------ experiment
    def _hyp(s):
        hid = s["approved_ids"][s.get("queue_index", 0)]
        return next(h for h in s["hypotheses"] if h["id"] == hid)

    @node("experiment_design")
    def experiment_design(s):
        h = _hyp(s)
        try:
            design = CodeExecutor(svc, s["run_id"]).design(h, s["papers"])
        except LLMUnavailable:
            raise
        except LLMError as e:
            outcome = {"hyp_id": h["id"], "status": "design_failed", "evaluation": {"evaluable": False,
                       "status": "design_failed", "reason": str(e)[:300]}, "review": {}, "artifacts": []}
            return {"outcomes": list(s.get("outcomes", [])) + [outcome], "queue_index": s.get("queue_index", 0) + 1,
                    "current": {}, "errors": [f"experiment design failed for {h['id']}: {e}"],
                    "_msg": "design failed; skipping hypothesis"}
        return {"current": {"hyp_id": h["id"], "design": design, "iteration": 0, "attempt": 0, "feedback": "",
                            "code": "", "last_exp": None, "best": None, "history": []},
                "_msg": f"{h['id']}: {design.get('baseline')} vs {design.get('proposed')} on {design.get('dataset')}"}

    @node("code_generation")
    def code_generation(s):
        c = dict(s["current"])
        try:
            code = CodeExecutor(svc, s["run_id"]).generate_code(_hyp(s), c["design"], c.get("feedback", ""),
                                                                 c.get("code", "") if c["iteration"] else "")
        except LLMUnavailable:
            raise
        except LLMError as e:
            c["last_exp"] = {"status": "codegen_failed", "stderr": str(e), "reward": -1.0, "code": c.get("code", "")}
            c["codegen_failed"] = True
            return {"current": c, "errors": [f"code generation failed: {e}"], "_msg": "code generation failed"}
        c.update(code=code, attempt=0, codegen_failed=False)
        return {"current": c, "_msg": f"{len(code.splitlines())} lines generated (iteration {c['iteration']})"}

    @node("sandbox_execution")
    def sandbox_execution(s):
        c = dict(s["current"])
        exp = CodeExecutor(svc, s["run_id"]).execute(c["code"], c["hyp_id"], c["iteration"], c["attempt"], c["design"])
        c["last_exp"] = exp
        c["history"] = c.get("history", []) + [{"iteration": c["iteration"], "attempt": c["attempt"],
                                                "status": exp["status"], "reward": exp["reward"]}]
        return {"current": c, "_msg": f"{exp['status']} in {exp['duration_s']}s (reward {exp['reward']})"}

    @node("auto_debug")
    def auto_debug(s):
        from ..sandbox import ExecutionResult
        c = dict(s["current"])
        e = c["last_exp"]
        er = ExecutionResult(status=e["status"], exit_code=e["exit_code"], stdout=e["stdout"] or "", stderr=e["stderr"] or "")
        c["attempt"] += 1
        try:
            c["code"] = CodeExecutor(svc, s["run_id"]).debug(c["code"], er, c["design"])
        except LLMUnavailable:
            raise
        except LLMError as ex:
            return {"current": c, "errors": [f"auto-debug failed: {ex}"], "_msg": "debug LLM call failed; re-running"}
        return {"current": c, "_msg": f"patched code after {e['status']} (attempt {c['attempt']})"}

    # ---------------------------------------------------------------- critic
    @node("statistical_evaluation")
    def statistical_evaluation(s):
        c = dict(s["current"])
        ev = Critic(svc, s["run_id"]).evaluate(c.get("last_exp"))
        c["evaluation"] = ev
        best = c.get("best")
        exp = c.get("last_exp")
        # reward-based selection: keep the best-scoring valid iteration
        if exp and ev.get("evaluable") and (best is None or exp["reward"] > best["exp"]["reward"]):
            c["best"] = {"exp": exp, "evaluation": ev}
        st = ev.get("statistics") or {}
        msg = (f"{ev.get('metric')}: baseline {st.get('baseline_mean')} vs proposed {st.get('proposed_mean')}, "
               f"p={st.get('primary_p_value')}") if ev.get("evaluable") else ev.get("reason", "")
        return {"current": c, "_msg": msg[:300]}

    @node("critic_review")
    def critic_review(s):
        p = P(s)
        c = dict(s["current"])
        critic = Critic(svc, s["run_id"])
        review = critic.review(_hyp(s), c.get("last_exp"), c["evaluation"], c["iteration"], int(p["max_revisions"]))
        c["review"] = review
        if review["verdict"] == "revise":
            c["feedback"] = critic.feedback_text(review)
            c["iteration"] += 1
            return {"current": c, "_msg": f"revision requested: {review['summary'][:200]}"}
        best = c.get("best") or {"exp": c.get("last_exp"), "evaluation": c["evaluation"]}
        exp = best["exp"] or {}
        outcome = {"hyp_id": c["hyp_id"], "design": c["design"], "evaluation": best["evaluation"], "review": review,
                   "status": exp.get("status", "not_run"), "reward": exp.get("reward"), "experiment_id": exp.get("id"),
                   "artifacts": exp.get("artifacts") or [], "iterations": c["iteration"] + 1,
                   "attempts": len(c.get("history", [])), "history": c.get("history", [])}
        outcomes = list(s.get("outcomes", [])) + [outcome]
        db.update_run(s["run_id"], critic=outcomes)
        return {"outcomes": outcomes, "queue_index": s.get("queue_index", 0) + 1, "current": {},
                "_msg": f"{c['hyp_id']} verdict: {review['verdict']}"}

    # ------------------------------------------------------------- synthesis
    @node("synthesis")
    def synthesis(s):
        report = Synthesizer(svc, s["run_id"]).synthesize(s)
        summary = {"title": report["title"], "files": report["files"], "integrity": report["integrity"]}
        db.update_run(s["run_id"], report=summary)
        return {"report": summary, "_msg": f"report written ({report['files'].get('pdf_renderer')})"}

    # --------------------------------------------------------------- routing
    def halted(s):
        return bool(s.get("_halt"))

    def after_search(s):
        return END if halted(s) else "pdf_processing"

    def after_analysis(s):
        if halted(s):
            return END
        return "hypothesis_generation" if s.get("llm_available", True) else "synthesis"

    def after_hypotheses(s):
        if halted(s):
            return END
        return "hypothesis_approval" if s.get("hypotheses") else "synthesis"

    def next_hypothesis(s):
        if halted(s):
            return END
        return "experiment_design" if s.get("queue_index", 0) < len(s.get("approved_ids") or []) else "synthesis"

    def after_design(s):
        if halted(s):
            return END
        if s.get("llm_available") is False:
            return "synthesis"
        if not (s.get("current") or {}).get("design"):  # design failed -> next hypothesis
            return next_hypothesis(s)
        return "code_generation"

    def after_codegen(s):
        if halted(s):
            return END
        c = s.get("current") or {}
        if not c.get("design"):  # LLM became unavailable mid-run
            return "synthesis"
        return "statistical_evaluation" if c.get("codegen_failed") else "sandbox_execution"

    def after_execution(s):
        if halted(s):
            return END
        c = s["current"]
        exp = c.get("last_exp") or {}
        if exp.get("status") in {"error", "timeout", "rejected"} and c["attempt"] < int(P(s)["max_debug_retries"]):
            return "auto_debug"
        return "statistical_evaluation"

    def after_review(s):
        if halted(s):
            return END
        if s.get("current", {}).get("review", {}).get("verdict") == "revise":
            return "code_generation"
        return next_hypothesis(s)

    def simple(nxt):
        return lambda s: END if halted(s) else nxt

    g = StateGraph(ResearchState)
    for fn in (literature_search, pdf_processing, rag_indexing, literature_analysis, hypothesis_generation,
               hypothesis_approval, experiment_design, code_generation, sandbox_execution, auto_debug,
               statistical_evaluation, critic_review, synthesis):
        g.add_node(fn.__name__, fn)
    g.add_edge(START, "literature_search")
    g.add_conditional_edges("literature_search", after_search, ["pdf_processing", END])
    g.add_conditional_edges("pdf_processing", simple("rag_indexing"), ["rag_indexing", END])
    g.add_conditional_edges("rag_indexing", simple("literature_analysis"), ["literature_analysis", END])
    g.add_conditional_edges("literature_analysis", after_analysis, ["hypothesis_generation", "synthesis", END])
    g.add_conditional_edges("hypothesis_generation", after_hypotheses, ["hypothesis_approval", "synthesis", END])
    g.add_conditional_edges("hypothesis_approval", next_hypothesis, ["experiment_design", "synthesis", END])
    g.add_conditional_edges("experiment_design", after_design,
                            ["code_generation", "experiment_design", "synthesis", END])
    g.add_conditional_edges("code_generation", after_codegen,
                            ["sandbox_execution", "statistical_evaluation", "synthesis", END])
    g.add_conditional_edges("sandbox_execution", after_execution, ["auto_debug", "statistical_evaluation", END])
    g.add_conditional_edges("auto_debug", simple("sandbox_execution"), ["sandbox_execution", END])
    g.add_conditional_edges("statistical_evaluation", simple("critic_review"), ["critic_review", END])
    g.add_conditional_edges("critic_review", after_review, ["code_generation", "experiment_design", "synthesis", END])
    g.add_edge("synthesis", END)
    return g


class ResearchRunner:
    """Creates, executes and resumes checkpointed research runs."""

    def __init__(self, svc: Services, checkpoint_path: str | None = None) -> None:
        self.svc = svc
        path = checkpoint_path or str(svc.settings.checkpoint_path)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self.checkpointer = SqliteSaver(self._conn)
        self.graph = build_graph(svc).compile(checkpointer=self.checkpointer)
        self._run_locks: dict[str, threading.Lock] = {}

    def _cfg(self, run_id: str) -> dict:
        return {"configurable": {"thread_id": run_id}, "recursion_limit": 150}

    def create(self, topic: str, params: dict | None = None) -> str:
        topic = (topic or "").strip()
        if len(topic) < 3:
            raise ValueError("topic must be at least 3 characters")
        merged = {**DEFAULT_PARAMS, **(params or {})}
        return self.svc.db.create_run(topic, merged)

    def _lock(self, run_id: str) -> threading.Lock:
        return self._run_locks.setdefault(run_id, threading.Lock())

    def _finish(self, run_id: str) -> dict:
        snap = self.graph.get_state(self._cfg(run_id))
        values = snap.values or {}
        if snap.next:
            status = "awaiting_approval"
        elif values.get("_halt"):
            status = "failed"
        else:
            status = "completed"
        errs = values.get("errors") or []
        self.svc.db.update_run(run_id, status=status, error="\n".join(errs[-10:]) if errs else None,
                               current_node=snap.next[0] if snap.next else None)
        return {"run_id": run_id, "status": status, "errors": errs}

    def execute(self, run_id: str) -> dict:
        run = self.svc.db.get_run(run_id)
        if not run:
            raise KeyError(run_id)
        with self._lock(run_id):
            try:
                init = {"run_id": run_id, "topic": run["topic"], "params": run["params"], "errors": [],
                        "outcomes": [], "queue_index": 0}
                self.graph.invoke(init, self._cfg(run_id))
            except Exception as e:
                log.exception("run %s crashed", run_id)
                self.svc.db.update_run(run_id, status="failed", error=f"{type(e).__name__}: {e}")
                return {"run_id": run_id, "status": "failed", "errors": [str(e)]}
            return self._finish(run_id)

    def resume(self, run_id: str, approved_ids: list[str]) -> dict:
        snap = self.graph.get_state(self._cfg(run_id))
        if not snap.next or "hypothesis_approval" not in snap.next:
            raise ValueError("run is not awaiting hypothesis approval")
        with self._lock(run_id):
            try:
                self.graph.invoke(Command(resume={"approved_ids": approved_ids}), self._cfg(run_id))
            except Exception as e:
                log.exception("run %s crashed after resume", run_id)
                self.svc.db.update_run(run_id, status="failed", error=f"{type(e).__name__}: {e}")
                return {"run_id": run_id, "status": "failed", "errors": [str(e)]}
            return self._finish(run_id)

    def state(self, run_id: str) -> dict:
        snap = self.graph.get_state(self._cfg(run_id))
        return {"next": list(snap.next or []), "values_keys": list((snap.values or {}).keys())}

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()
