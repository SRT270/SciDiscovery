"""Agent 4 - Critic.

Deterministic statistics (tests, CIs, effect sizes, leakage heuristics) plus an
LLM methodology review. Hard rules override the LLM: leakage or invalid results
force a revision while the revision budget lasts.
"""
from __future__ import annotations

import logging

from ..llm.base import LLMError
from ..services import Services
from ..stats import compare_scores, detect_leakage, validate_result
from .common import as_json, truncate

log = logging.getLogger(__name__)
AGENT = "critic"


class Critic:
    def __init__(self, svc: Services, run_id: str) -> None:
        self.svc = svc
        self.run_id = run_id
        self.llm = svc.llm(run_id)

    def evaluate(self, exp: dict | None) -> dict:
        """Statistical evaluation of one experiment (no LLM)."""
        if not exp:
            return {"status": "no_experiment", "evaluable": False, "reason": "no experiment was run"}
        if exp["status"] == "sandbox_unavailable":
            return {"status": "sandbox_unavailable", "evaluable": False,
                    "reason": "experiment code was generated but not executed because the Docker sandbox is unavailable"}
        if exp["status"] != "success":
            return {"status": exp["status"], "evaluable": False,
                    "reason": f"experiment did not complete successfully ({exp['status']})"}
        r = exp.get("result") or {}
        problems = validate_result(r)
        if problems:
            return {"status": "invalid_result", "evaluable": False, "reason": "; ".join(problems)}
        stats = compare_scores(r["baseline_scores"], r["proposed_scores"],
                               higher_is_better=bool(r.get("higher_is_better", True)))
        leakage = detect_leakage(exp.get("code", ""), r)
        return {"status": "ok", "evaluable": True, "metric": r.get("metric"), "dataset": r.get("dataset"),
                "baseline_name": r.get("baseline_name"), "proposed_name": r.get("proposed_name"),
                "protocol": r.get("protocol"), "extra": r.get("extra"), "statistics": stats,
                "leakage_flags": leakage, "reward": exp.get("reward")}

    def review(self, hyp: dict, exp: dict | None, evaluation: dict, revision: int, max_revisions: int) -> dict:
        can_revise = revision < max_revisions
        # ---- rule-based verdict (always computed, used if LLM unavailable)
        if not evaluation.get("evaluable"):
            rule = "revise" if (can_revise and evaluation.get("status") in {"invalid_result"}) else "inconclusive"
        elif evaluation["leakage_flags"]:
            rule = "revise" if can_revise else "accept_with_caveats"
        else:
            rule = "accept"
        review = {"verdict": rule, "rule_verdict": rule, "issues": list(evaluation.get("leakage_flags") or []),
                  "suggestions": [], "methodology_assessment": "", "summary": evaluation.get("reason", ""),
                  "confidence": None, "revision": revision}

        if not self.llm.available or not exp or exp.get("status") in {"sandbox_unavailable"}:
            if not self.llm.available:
                review["summary"] = (review["summary"] + " (LLM unavailable: rule-based review only)").strip()
            return review

        prompt = f"""You are a rigorous peer reviewer of a machine-learning experiment.
Hypothesis: {as_json({k: hyp.get(k) for k in ('statement', 'null_hypothesis', 'methodology', 'proxy_limitations')})}
Experiment design: {as_json(exp.get('design'))}
Code:
```python
{truncate(exp.get('code'), 9000)}
```
Execution status: {exp.get('status')}
Statistical evaluation computed by the system (authoritative, do not recompute):
{as_json(evaluation)}

Assess: validity of the baseline, evaluation protocol, data leakage, statistical power, whether the
result actually tests the hypothesis, and threats to validity. Do not invent numbers.
Return JSON: {{"verdict": "accept" | "revise" | "reject",
 "methodology_assessment": "...", "issues": ["..."], "suggestions": ["concrete code-level changes"],
 "supports_hypothesis": "yes" | "no" | "inconclusive", "confidence": 0-1, "summary": "2-3 sentences"}}
Choose "revise" only for fixable problems that would materially change the conclusion."""
        try:
            llm = self.llm.generate_json(prompt, agent=AGENT)
        except LLMError as e:
            review["summary"] += f" (LLM review failed: {e})"
            return review
        verdict = llm.get("verdict", "accept")
        if verdict not in {"accept", "revise", "reject"}:
            verdict = "accept"
        # hard rules: leakage forces revise while budget lasts; no revision past budget
        if rule == "revise":
            verdict = "revise"
        if verdict == "revise" and not can_revise:
            verdict = "accept_with_caveats"
        review.update({
            "verdict": verdict,
            "methodology_assessment": llm.get("methodology_assessment", ""),
            "issues": list(dict.fromkeys(review["issues"] + [str(i) for i in (llm.get("issues") or [])])),
            "suggestions": [str(s) for s in (llm.get("suggestions") or [])],
            "supports_hypothesis": llm.get("supports_hypothesis"),
            "confidence": llm.get("confidence"),
            "summary": llm.get("summary", ""),
        })
        return review

    @staticmethod
    def feedback_text(review: dict) -> str:
        items = review.get("issues", []) + review.get("suggestions", [])
        return "\n".join(f"- {i}" for i in items[:12])
