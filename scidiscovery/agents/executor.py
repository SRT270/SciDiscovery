"""Agent 3 - Code Executor.

design experiment -> generate Python -> static safety check -> Docker sandbox ->
on failure: diagnose + patch (bounded retries) -> reward vs. baseline.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

from ..llm.base import LLMError, LLMUnavailable
from ..sandbox import ExecutionResult, check_code
from ..services import Services
from ..stats import compare_scores, compute_reward, detect_leakage, validate_result
from .common import as_json, strip_code_fences, truncate
from .hypothesis import SANDBOX_CAPABILITIES

log = logging.getLogger(__name__)
AGENT = "code_executor"

RESULT_CONTRACT = """Result contract (mandatory):
- At the end, print exactly one line:
  SCIDISCOVERY_RESULT: <json>
  where <json> is a single-line JSON object with keys:
    "metric": str, "higher_is_better": bool,
    "baseline_name": str, "proposed_name": str,
    "baseline_scores": [float, ...], "proposed_scores": [float, ...],   # same folds/seeds, same order (paired)
    "dataset": str, "n_samples": int, "protocol": str,
    "extra": {...}   # optional additional metrics (e.g. per-fold training time)
- Use at least 5 paired evaluations (e.g. RepeatedStratifiedKFold or 5-10 seeds).
- Save at least one matplotlib figure (Agg backend) as PNG into os.environ.get("OUTPUT_DIR", ".")
  comparing baseline vs proposed. Use plt.savefig(...) then plt.close().
- Put ALL preprocessing (scaling, feature selection, resampling) inside an sklearn Pipeline or fit it
  on training folds only - never on the full dataset.
- Set random seeds (numpy, random_state, torch.manual_seed).
- No network access, no subprocess, no reading files other than sklearn bundled datasets.
- Keep total runtime under 3 minutes on 2 CPU cores; keep torch models small.
- Use json.dumps with plain Python floats (convert numpy types with float())."""


class CodeExecutor:
    def __init__(self, svc: Services, run_id: str) -> None:
        self.svc = svc
        self.run_id = run_id
        self.llm = svc.llm(run_id)
        self.run_dir = svc.settings.run_dir(run_id)

    def _require_llm(self):
        if not self.llm.available:
            raise LLMUnavailable("Experiment design/code generation requires an LLM (set GEMINI_API_KEY)")

    # ---------------------------------------------------------------- design
    def design(self, hyp: dict, papers: list[dict], feedback: str = "") -> dict:
        self._require_llm()
        refs = [{"paper_id": p["paper_id"], "title": p["title"],
                 "methodology": (p.get("analysis") or {}).get("methodology"),
                 "datasets": (p.get("analysis") or {}).get("datasets")}
                for p in papers if p["paper_id"] in hyp.get("supporting_paper_ids", [])]
        prompt = f"""Design a computational experiment to test this hypothesis.
Hypothesis: {as_json(hyp)}
Related methodology from supporting papers: {as_json(refs)}
{SANDBOX_CAPABILITIES}
{('Critic feedback from the previous iteration (address it): ' + feedback) if feedback else ''}
Return JSON: {{"dataset": "...", "dataset_justification": "...", "baseline": "...", "proposed": "...",
 "metric": "...", "higher_is_better": true, "protocol": "e.g. 5x2 repeated stratified CV",
 "n_evaluations": 10, "controls": ["..."], "success_criterion": "...", "threats_to_validity": ["..."]}}"""
        res = self.llm.generate_json(prompt, agent=AGENT)
        if not isinstance(res, dict):
            raise LLMError("experiment design is not an object")
        return res

    # ------------------------------------------------------------------ code
    def generate_code(self, hyp: dict, design: dict, feedback: str = "", previous_code: str = "") -> str:
        self._require_llm()
        fb = f"Critic feedback to address in this revision:\n{feedback}" if feedback else ""
        prev = (
            "Previous version of the script (improve it, keep what works):\n```python\n"
            + truncate(previous_code, 8000) + "\n```"
        ) if previous_code else ""
        prompt = f"""Write a complete, self-contained Python 3.11 script implementing this experiment.
Hypothesis: {hyp['statement']}
Experiment design: {as_json(design)}
{RESULT_CONTRACT}
{fb}
{prev}
Return only the Python code in a single ```python block."""
        return strip_code_fences(self.llm.generate(prompt, agent=AGENT, temperature=0.2))

    def debug(self, code: str, result: ExecutionResult, design: dict) -> str:
        self._require_llm()
        prompt = f"""The following experiment script failed in the sandbox.
Status: {result.status}
Exit code: {result.exit_code}
STDERR (tail):
{truncate(result.stderr[-4000:], 4000)}
STDOUT (tail):
{truncate(result.stdout[-2000:], 2000)}

Script:
```python
{truncate(code, 10000)}
```
Experiment design: {as_json(design)}
{RESULT_CONTRACT}
Diagnose the root cause, then return the full corrected script in a single ```python block.
Do not remove the baseline comparison or weaken the evaluation to make it pass."""
        return strip_code_fences(self.llm.generate(prompt, agent=AGENT, temperature=0.1))

    # ------------------------------------------------------------------- run
    def execute(self, code: str, hyp_id: str, iteration: int, attempt: int, design: dict) -> dict:
        workdir = self.run_dir / "experiments" / f"{hyp_id}_it{iteration}_a{attempt}"
        workdir.mkdir(parents=True, exist_ok=True)
        res = self.svc.sandbox.run(code, workdir)
        exp = {
            "id": f"{self.run_id[-6:]}-{hyp_id}-{iteration}-{attempt}",
            "hyp_id": hyp_id, "iteration": iteration, "attempt": attempt, "status": res.status,
            "code": code, "stdout": res.stdout, "stderr": res.stderr or res.message, "exit_code": res.exit_code,
            "duration_s": res.duration_s, "result": res.result, "artifacts": res.artifacts, "design": design,
            "created_at": time.time(),
        }
        if res.status == "success":
            problems = validate_result(res.result)
            if problems:
                exp["status"] = "error"
                exp["stderr"] = (exp["stderr"] or "") + "\n[contract] invalid result: " + "; ".join(problems)
        exp["reward"] = self.reward(exp)
        self.svc.db.save_experiment(self.run_id, exp)
        return exp

    @staticmethod
    def reward(exp: dict) -> float:
        if exp["status"] != "success" or not exp.get("result"):
            return -1.0
        r = exp["result"]
        try:
            ev = compare_scores(r["baseline_scores"], r["proposed_scores"],
                                higher_is_better=bool(r.get("higher_is_better", True)))
        except (ValueError, KeyError):
            return -1.0
        return compute_reward("success", ev, detect_leakage(exp.get("code", ""), r))

    @staticmethod
    def static_check(code: str):
        return check_code(code)
