"""Agent 2 - Hypothesis Generator.

Generates testable hypotheses from identified gaps, grounds each in retrieved
papers, and ranks them by feasibility, evidence and novelty. Novelty combines
the model's estimate with an embedding-based measure (1 - max cosine similarity
to any retrieved abstract), so a hypothesis that restates an existing paper is
penalised automatically.
"""
from __future__ import annotations

import logging

from ..llm.base import LLMError, LLMUnavailable
from ..services import Services
from .common import GROUNDING_RULES, as_json, clamp_score, truncate, valid_ids

log = logging.getLogger(__name__)
AGENT = "hypothesis_generator"

SANDBOX_CAPABILITIES = """Experiment constraints (the experiment will run automatically):
- Offline CPU-only Python sandbox, about 5 minutes runtime, 2 GB RAM, NO internet.
- Libraries: numpy, pandas, scipy, scikit-learn, torch (CPU), matplotlib.
- Data: scikit-learn bundled datasets only (load_iris, load_wine, load_breast_cancer, load_digits,
  load_diabetes, load_linnerud) or synthetic data generated in code (make_classification,
  make_regression, make_moons, simulated time series / signals, etc.).
- The experiment must compare a proposed method against a clearly defined baseline over
  multiple folds or seeds so a paired statistical test can be applied."""

WEIGHTS = {"feasibility": 0.35, "evidence": 0.30, "novelty": 0.35}


class HypothesisGenerator:
    def __init__(self, svc: Services, run_id: str) -> None:
        self.svc = svc
        self.run_id = run_id
        self.llm = svc.llm(run_id)

    def generate(self, topic: str, papers: list[dict], gaps: list[dict], n: int = 4) -> tuple[list[dict], list[str]]:
        if not self.llm.available:
            raise LLMUnavailable("Hypothesis generation requires an LLM (set GEMINI_API_KEY)")
        allowed = {p["paper_id"] for p in papers}
        corpus = [{"paper_id": p["paper_id"], "title": p["title"], "year": p.get("year"),
                   "summary": (p.get("analysis") or {}).get("summary") or truncate(p["abstract"], 400),
                   "limitations": (p.get("analysis") or {}).get("limitations")} for p in papers]
        evidence = []
        for g in gaps[:6]:
            for h in self.svc.store.query(g.get("description") or g.get("title", ""), k=3, run_id=self.run_id):
                evidence.append({"gap": g["id"], "paper_id": h["metadata"]["paper_id"],
                                 "page": h["metadata"].get("page"), "text": truncate(h["text"], 400)})

        prompt = f"""Research topic: {topic}

Research gaps identified by the literature review:
{as_json(gaps)}

Papers:
{as_json(corpus)}

Retrieved supporting passages:
{as_json(evidence[:15])}

{GROUNDING_RULES}

{SANDBOX_CAPABILITIES}

Generate {n} distinct, falsifiable hypotheses that address the gaps AND can be tested under the
constraints above (a computational proxy experiment is acceptable if you state the proxy explicitly).
Return JSON: {{"hypotheses": [{{
  "title": "short title",
  "statement": "If ..., then ... (falsifiable, directional)",
  "null_hypothesis": "...",
  "research_question": "...",
  "gap_ids": ["G1"],
  "independent_variables": ["..."], "dependent_variables": ["..."], "controlled_variables": ["..."],
  "methodology": "how the experiment tests it, including baseline, dataset, metric and protocol",
  "expected_outcome": "...",
  "proxy_limitations": "how the computational test differs from the real-world question",
  "supporting_paper_ids": ["paper_id", ...],
  "rationale": "why the cited evidence motivates this hypothesis",
  "feasibility": 0-10, "evidence_strength": 0-10, "novelty": 0-10
}}]}}"""
        try:
            res = self.llm.generate_json(prompt, agent=AGENT, temperature=0.6)
        except LLMError as e:
            raise LLMError(f"hypothesis generation failed: {e}") from e

        errors: list[str] = []
        raw = res.get("hypotheses") if isinstance(res, dict) else res
        hyps = []
        abstracts = [f"{p['title']}. {p['abstract']}" for p in papers]
        for i, h in enumerate(raw or [], start=1):
            if not isinstance(h, dict) or not h.get("statement"):
                continue
            support = valid_ids(h.get("supporting_paper_ids"), allowed)
            if not support:
                errors.append(f"dropped hypothesis '{h.get('title')}' - no valid supporting papers")
                continue
            try:
                sims = self.svc.store.similarity(h["statement"], abstracts)
                embed_novelty = round((1 - max(sims)) * 10 / 0.7, 2) if sims else 5.0  # sim 0.3 -> 10
                embed_novelty = clamp_score(embed_novelty)
            except Exception as e:
                log.warning("embedding novelty failed: %s", e)
                embed_novelty, sims = 5.0, []
            llm_nov = clamp_score(h.get("novelty"))
            novelty = round(0.5 * llm_nov + 0.5 * embed_novelty, 2)
            feas = clamp_score(h.get("feasibility"))
            evid = clamp_score(h.get("evidence_strength"))
            # evidence bonus for more distinct supporting papers (max +1)
            evid = min(10.0, evid + 0.25 * (len(set(support)) - 1))
            score = round(WEIGHTS["feasibility"] * feas + WEIGHTS["evidence"] * evid + WEIGHTS["novelty"] * novelty, 3)
            hyps.append({
                "id": f"H{i}",
                "title": h.get("title", f"Hypothesis {i}"),
                "statement": h["statement"],
                "null_hypothesis": h.get("null_hypothesis", ""),
                "research_question": h.get("research_question", ""),
                "gap_ids": [g for g in (h.get("gap_ids") or []) if any(g == x["id"] for x in gaps)],
                "independent_variables": h.get("independent_variables") or [],
                "dependent_variables": h.get("dependent_variables") or [],
                "controlled_variables": h.get("controlled_variables") or [],
                "methodology": h.get("methodology", ""),
                "expected_outcome": h.get("expected_outcome", ""),
                "proxy_limitations": h.get("proxy_limitations", ""),
                "supporting_paper_ids": support,
                "rationale": h.get("rationale", ""),
                "scores": {"feasibility": feas, "evidence": round(evid, 2), "novelty": novelty,
                           "novelty_llm": llm_nov, "novelty_embedding": embed_novelty,
                           "max_similarity_to_corpus": round(max(sims), 3) if sims else None},
                "score": score,
            })
        hyps.sort(key=lambda x: x["score"], reverse=True)
        for rank, h in enumerate(hyps, start=1):
            h["rank"] = rank
        self.svc.db.save_hypotheses(self.run_id, hyps)
        return hyps, errors
