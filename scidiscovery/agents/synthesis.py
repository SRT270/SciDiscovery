"""Agent 5 - Synthesis.

Builds a structured research paper from literature, hypotheses, experiments and
critic reviews. Anti-fabrication measures:
  * numeric results tables are generated programmatically from the statistics;
  * the LLM may cite only provided paper_ids; unknown citations are removed;
  * decimal numbers in the prose that do not occur in the provided facts are
    flagged as "unverified_numbers" in the report metadata;
  * if no experiment executed, the report says so explicitly.
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

from ..llm.base import LLMError
from ..reports import write_report
from ..reports.latex import CITE_RE, _split_keys
from ..services import Services
from .common import GROUNDING_RULES, as_json, truncate

log = logging.getLogger(__name__)
AGENT = "synthesis"
# decimals such as 0.912 or -3.5; a trailing sentence period is allowed, "1.2.3" style versions are not
NUM_RE = re.compile(r"(?<![\w.])-?\d+\.\d+(?!\w)(?!\.\d)")


def _numbers_in(obj) -> set[str]:
    s = json.dumps(obj, default=str)
    out = set()
    for m in NUM_RE.findall(s):
        v = float(m)
        for nd in (1, 2, 3, 4):
            out.add(f"{v:.{nd}f}")
        if abs(v) <= 1.0:  # the same value written as a percentage
            for nd in (1, 2):
                out.add(f"{v * 100:.{nd}f}")
        out.add(m)
    return out


class Synthesizer:
    def __init__(self, svc: Services, run_id: str) -> None:
        self.svc = svc
        self.run_id = run_id
        self.llm = svc.llm(run_id)
        self.run_dir = svc.settings.run_dir(run_id)

    def _facts(self, state: dict) -> dict:
        hyps = {h["id"]: h for h in state.get("hypotheses", [])}
        outcomes = []
        for o in state.get("outcomes", []):
            h = hyps.get(o["hyp_id"], {})
            outcomes.append({"hyp_id": o["hyp_id"], "statement": h.get("statement"),
                             "design": o.get("design"), "evaluation": o.get("evaluation"),
                             "critic": {k: (o.get("review") or {}).get(k) for k in
                                        ("verdict", "summary", "issues", "supports_hypothesis", "methodology_assessment")},
                             "attempts": o.get("attempts"), "iterations": o.get("iterations"),
                             "final_status": o.get("status")})
        return {
            "topic": state["topic"],
            "papers": [{"paper_id": p["paper_id"], "title": p["title"], "year": p.get("year"),
                        "summary": (p.get("analysis") or {}).get("summary"),
                        "limitations": (p.get("analysis") or {}).get("limitations")} for p in state.get("papers", [])],
            "literature_summary": state.get("literature_summary", ""),
            "gaps": state.get("gaps", []),
            "hypotheses": [{k: h.get(k) for k in ("id", "title", "statement", "score", "approved", "supporting_paper_ids")}
                           for h in state.get("hypotheses", [])],
            "experiments": outcomes,
        }

    def _tables(self, state: dict) -> tuple[dict, dict]:
        hyp_tbl = {"caption": "Generated hypotheses ranked by combined feasibility / evidence / novelty score",
                   "columns": ["ID", "Hypothesis", "Feas.", "Evid.", "Nov.", "Score", "Approved"],
                   "rows": []}
        for h in state.get("hypotheses", []):
            s = h.get("scores", {})
            hyp_tbl["rows"].append([h["id"], truncate(h["title"], 60), s.get("feasibility"), s.get("evidence"),
                                    s.get("novelty"), h.get("score"), "yes" if h.get("approved") else "no"])
        res_tbl = {"caption": "Experimental results (computed by the Critic agent; paired tests across folds/seeds)",
                   "columns": ["Hyp.", "Metric", "Baseline mean", "Proposed mean", "Diff. 95% CI", "p-value",
                               "Effect (d_z)", "Verdict"], "rows": []}
        for o in state.get("outcomes", []):
            ev = o.get("evaluation") or {}
            st = ev.get("statistics") or {}
            ci = st.get("diff_ci95_bootstrap")
            res_tbl["rows"].append([
                o["hyp_id"], ev.get("metric") or "--",
                st.get("baseline_mean"), st.get("proposed_mean"),
                f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "--",
                st.get("primary_p_value"), st.get("cohens_dz", st.get("cohens_d")),
                (o.get("review") or {}).get("verdict") if ev.get("evaluable") else ev.get("status", "not run"),
            ])
        return hyp_tbl, res_tbl

    def _figures(self, state: dict) -> tuple[list[dict], list[dict]]:
        exp_figs, lit_figs = [], []
        for o in state.get("outcomes", []):
            for a in (o.get("artifacts") or [])[:2]:
                if a.lower().endswith(".png") and Path(a).exists():
                    exp_figs.append({"path": a, "file": f"exp_{o['hyp_id']}_{Path(a).name}",
                                     "caption": f"Experiment output for {o['hyp_id']} (generated in the Docker sandbox)."})
        papers = {p["paper_id"]: p for p in state.get("papers", [])}
        for f in self.svc.db.get_figures(self.run_id):
            a = f.get("analysis") or {}
            if f.get("image_path") and a.get("interpretation") and not a.get("error") and len(lit_figs) < 3:
                p = papers.get(f["paper_id"], {})
                lit_figs.append({"path": f["image_path"], "file": f"lit_{Path(f['image_path']).name}",
                                 "caption": f"{f['kind'].title()} reproduced from [@{p.get('cite_key', '')}], page {f['page']}. "
                                            f"Vision-model interpretation: {truncate(a['interpretation'], 300)}"})
        return exp_figs, lit_figs

    def synthesize(self, state: dict) -> dict:
        papers = state.get("papers", [])
        id_to_key = {p["paper_id"]: p["cite_key"] for p in papers}
        valid_keys = set(id_to_key.values())
        facts = self._facts(state)
        hyp_tbl, res_tbl = self._tables(state)
        exp_figs, lit_figs = self._figures(state)
        any_exec = any((o.get("evaluation") or {}).get("evaluable") for o in state.get("outcomes", []))

        sections_text: dict = {}
        unverified: list[str] = []
        dropped_cites = 0
        if self.llm.available:
            prompt = f"""Write a scientific research paper from the facts below.
FACTS (the only source of truth):
{truncate(as_json(facts), 30000)}

{GROUNDING_RULES}
- Cite papers with markers like [@arxiv:2401.01234] using the paper_id values above. Never cite anything else.
- Report only numbers that appear in FACTS. Do not round differently than 3 decimals.
- {"Experiments were executed; describe them accurately, including negative or null results." if any_exec else
   "NO experiment produced evaluable results. State this clearly; present hypotheses as proposed, not confirmed."}
- Plain text only (no LaTeX, no markdown). Separate paragraphs with a blank line.
Return JSON: {{"title": "...", "abstract": "...", "introduction": "...", "related_work": "...",
 "methods": "...", "results": "...", "discussion": "...", "limitations": "...", "conclusion": "..."}}"""
            try:
                sections_text = self.llm.generate_json(prompt, agent=AGENT, temperature=0.3)
            except LLMError as e:
                log.error("synthesis LLM failed: %s", e)
                sections_text = {}

        if not sections_text:
            sections_text = self._fallback_text(state, any_exec)

        # numbers may also come from vision-model readings of literature figures quoted in captions
        allowed_nums = _numbers_in(facts) | _numbers_in([hyp_tbl, res_tbl]) | _numbers_in(
            [f["caption"] for f in lit_figs + exp_figs])

        def clean(text: str) -> str:
            nonlocal dropped_cites
            text = str(text or "")

            def repl(m):
                nonlocal dropped_cites
                keys = []
                for k in _split_keys(m.group(1)):
                    key = id_to_key.get(k, k if k in valid_keys else None)
                    if key:
                        keys.append(key)
                    else:
                        dropped_cites += 1
                return "[@" + ",".join(keys) + "]" if keys else ""

            text = CITE_RE.sub(repl, text)
            # also catch bare [arxiv:...] style citations
            text = re.sub(r"\[((?:arxiv|pubmed):[^\]\s,]+(?:\s*,\s*(?:arxiv|pubmed):[^\]\s,]+)*)\]",
                          lambda m: "[@" + ",".join(id_to_key[x.strip()] for x in m.group(1).split(",")
                                                     if x.strip() in id_to_key) + "]"
                          if any(x.strip() in id_to_key for x in m.group(1).split(",")) else "", text)
            for n in NUM_RE.findall(text):
                if n not in allowed_nums and n not in unverified:
                    unverified.append(n)
            return text

        def sec(heading, key, tables=None, figures=None):
            return {"heading": heading, "body": clean(sections_text.get(key, "")),
                    "tables": tables or [], "figures": figures or []}

        sections = [
            sec("Introduction", "introduction"),
            sec("Related Work", "related_work", figures=lit_figs),
            sec("Hypotheses and Methods", "methods", tables=[hyp_tbl]),
            sec("Results", "results", tables=[res_tbl] if state.get("outcomes") else [], figures=exp_figs),
            sec("Discussion", "discussion"),
            sec("Limitations", "limitations"),
            sec("Conclusion", "conclusion"),
        ]
        for s in sections:
            for f in s["figures"]:
                f["caption"] = clean(f["caption"])
        abstract = clean(sections_text.get("abstract", ""))
        cited = set()
        for txt in [abstract] + [s["body"] for s in sections] + [f["caption"] for s in sections for f in s["figures"]]:
            for m in CITE_RE.finditer(txt):
                cited.update(k for k in _split_keys(m.group(1)) if k in valid_keys)
        # reference list: cited papers first, then the rest of the reviewed corpus
        refs = sorted(papers, key=lambda p: (p["cite_key"] not in cited, p["cite_key"]))
        report = {
            "run_id": self.run_id,
            "title": str(sections_text.get("title") or f"Autonomous investigation: {state['topic']}"),
            "topic": state["topic"],
            "date": time.strftime("%Y-%m-%d"),
            "abstract": abstract,
            "sections": sections,
            "references": [{"key": p["cite_key"], "paper_id": p["paper_id"], "authors": p.get("authors"),
                            "title": p["title"], "venue": p.get("venue"), "year": p.get("year"),
                            "url": p.get("url"), "doi": p.get("doi"), "cited": p["cite_key"] in cited} for p in refs],
            "integrity": {"experiments_executed": any_exec, "dropped_invalid_citations": dropped_cites,
                          "unverified_numbers": unverified, "llm_generated_prose": self.llm.available},
        }
        info = write_report(report, self.run_dir / "report", self.svc.settings.latex_engine)
        report["files"] = info
        (self.run_dir / "report" / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
        return report

    def _fallback_text(self, state: dict, any_exec: bool) -> dict:
        """Template-based report text when the LLM is unavailable (no generated claims)."""
        papers = state.get("papers", [])
        cites = ", ".join(f"[@{p['paper_id']}]" for p in papers[:8])
        hyps = state.get("hypotheses", [])
        return {
            "title": f"SciDiscovery run report: {state['topic']}",
            "abstract": f"This report documents an automated research run on '{state['topic']}'. "
                        f"{len(papers)} papers were retrieved and {len(hyps)} hypotheses were recorded. "
                        + ("Experiments were executed; see the Results table." if any_exec else
                           "No experiment produced evaluable results."),
            "introduction": f"Topic: {state['topic']}.",
            "related_work": (state.get("literature_summary") or "Retrieved literature: ") + " " + cites,
            "methods": "Hypotheses were generated and ranked as shown in the table.",
            "results": "See the results table; all values are computed by the Critic agent." if any_exec else
                       "No experiments were executed.",
            "discussion": "The language model was unavailable; no interpretive discussion was generated.",
            "limitations": "Prose sections are template-based because the LLM was unavailable.",
            "conclusion": "See tables above.",
        }
