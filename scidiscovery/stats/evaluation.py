"""Statistical evaluation of experiment results against a baseline.

Experiments report per-fold / per-seed scores for a baseline and a proposed
method (see the result contract in agents/executor.py). Everything here is
deterministic: the LLM never computes the numbers that appear in a report.
"""
from __future__ import annotations

import ast
import math
import re
from typing import Any

import numpy as np
from scipy import stats


def _ci_mean(x: np.ndarray, conf: float = 0.95) -> tuple[float, float]:
    if len(x) < 2:
        return (float(x.mean()), float(x.mean())) if len(x) else (math.nan, math.nan)
    sem = stats.sem(x)
    if sem == 0:
        return float(x.mean()), float(x.mean())
    h = sem * stats.t.ppf((1 + conf) / 2, len(x) - 1)
    return float(x.mean() - h), float(x.mean() + h)


def _bootstrap_ci(diff: np.ndarray, conf: float = 0.95, n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    if len(diff) < 2:
        return float(diff.mean()), float(diff.mean())
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [(1 - conf) / 2 * 100, (1 + conf) / 2 * 100])
    return float(lo), float(hi)


def _clean(v: Any) -> Any:
    if isinstance(v, (np.floating, float)):
        return None if (math.isnan(v) or math.isinf(v)) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def compare_scores(
    baseline: list[float], proposed: list[float], *, higher_is_better: bool = True,
    paired: bool = True, alpha: float = 0.05,
) -> dict:
    """Compare proposed vs baseline scores with appropriate tests, CIs and effect size."""
    b = np.asarray(baseline, dtype=float)
    p = np.asarray(proposed, dtype=float)
    if len(b) == 0 or len(p) == 0:
        raise ValueError("baseline and proposed scores must be non-empty")
    if not (np.isfinite(b).all() and np.isfinite(p).all()):
        raise ValueError("scores contain NaN/inf")
    paired = paired and len(b) == len(p)
    sign = 1.0 if higher_is_better else -1.0
    out: dict[str, Any] = {
        "n_baseline": len(b), "n_proposed": len(p), "paired": paired, "alpha": alpha,
        "higher_is_better": higher_is_better,
        "baseline_mean": b.mean(), "baseline_std": b.std(ddof=1) if len(b) > 1 else 0.0,
        "proposed_mean": p.mean(), "proposed_std": p.std(ddof=1) if len(p) > 1 else 0.0,
        "baseline_ci95": _ci_mean(b), "proposed_ci95": _ci_mean(p),
    }
    raw_diff = p.mean() - b.mean()
    out["mean_difference"] = raw_diff
    out["improvement"] = sign * raw_diff  # >0 means proposed is better
    out["relative_improvement"] = sign * raw_diff / abs(b.mean()) if b.mean() != 0 else None
    tests: dict[str, Any] = {}

    if paired and len(b) >= 2:
        d = p - b
        out["diff_ci95_bootstrap"] = _bootstrap_ci(d)
        out["diff_ci95_t"] = _ci_mean(d)
        sd = d.std(ddof=1)
        out["cohens_dz"] = (d.mean() / sd) if sd > 0 else (math.inf if d.mean() != 0 else 0.0)
        if sd > 0:
            t = stats.ttest_rel(p, b)
            tests["paired_t"] = {"statistic": t.statistic, "p_value": t.pvalue}
        if np.count_nonzero(d) >= 5:
            w = stats.wilcoxon(p, b, zero_method="wilcox")
            tests["wilcoxon"] = {"statistic": w.statistic, "p_value": w.pvalue}
    elif len(b) >= 2 and len(p) >= 2:
        t = stats.ttest_ind(p, b, equal_var=False)
        tests["welch_t"] = {"statistic": t.statistic, "p_value": t.pvalue}
        u = stats.mannwhitneyu(p, b, alternative="two-sided")
        tests["mann_whitney_u"] = {"statistic": u.statistic, "p_value": u.pvalue}
        pooled = math.sqrt((b.var(ddof=1) + p.var(ddof=1)) / 2)
        out["cohens_d"] = raw_diff / pooled if pooled > 0 else 0.0

    out["tests"] = tests
    primary = next((tests[k]["p_value"] for k in ("paired_t", "welch_t", "wilcoxon", "mann_whitney_u") if k in tests), None)
    out["primary_p_value"] = primary
    out["significant"] = bool(primary is not None and primary < alpha)
    if primary is None:
        out["note"] = "Too few samples (or zero variance) for a significance test; treat as descriptive only."
    out["conclusion"] = (
        "proposed significantly better" if out["significant"] and out["improvement"] > 0 else
        "proposed significantly worse" if out["significant"] and out["improvement"] < 0 else
        "no statistically significant difference"
    )
    return _clean(out)


LEAK_PATTERNS = [
    (r"\.fit(?:_transform)?\(\s*X\s*[,)]", "a transformer/model is fit on the full feature matrix X; fit only on training folds"),
    (r"\.fit(?:_transform)?\([^)]*X_test", "fit called with test data"),
    (r"\.fit(?:_transform)?\([^)]*y_test", "fit called with test labels"),
    (r"SelectKBest|RFE\(|mutual_info", None),  # checked contextually below
]


def detect_leakage(code: str, result: dict | None = None) -> list[str]:
    """Heuristic detection of data leakage and methodological red flags."""
    issues: list[str] = []
    code = code or ""
    lines = code.splitlines()
    split_line = next((i for i, l in enumerate(lines) if re.search(r"train_test_split|KFold|StratifiedKFold|cross_val", l)), None)
    uses_pipeline = "Pipeline(" in code or "make_pipeline(" in code

    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("#"):
            continue
        if re.search(r"\.(fit_transform|fit)\(\s*X\s*[,)]", s) and re.search(
                r"Scaler|PCA|Imputer|SelectKBest|Encoder|Normalizer|TfidfVectorizer|CountVectorizer|SMOTE|\bscaler\b|\bpca\b|selector",
                s + " " + (lines[i - 1] if i else ""), re.I):
            if split_line is None or i < split_line or not uses_pipeline:
                issues.append(f"line {i + 1}: preprocessing fit on the full dataset before/outside the CV split "
                              "(use a Pipeline fit on training folds)")
        if re.search(r"\.fit(?:_transform)?\([^)]*\b(X_test|y_test)\b", s):
            issues.append(f"line {i + 1}: model/transformer fit on test data")
        if re.search(r"SMOTE|RandomOverSampler", s) and split_line is not None and i < split_line:
            issues.append(f"line {i + 1}: resampling applied before the train/test split")

    if result:
        for key in ("baseline_scores", "proposed_scores"):
            vals = result.get(key) or []
            if vals and all(isinstance(v, (int, float)) for v in vals):
                hib = result.get("higher_is_better", True)
                if hib and min(vals) >= 0.999 and result.get("metric", "").lower() in {"accuracy", "auc", "roc_auc", "f1", "f1_macro"}:
                    issues.append(f"{key}: near-perfect scores in every fold - check for target leakage or a trivial task")
                if len(vals) > 1 and float(np.std(vals)) == 0.0:
                    issues.append(f"{key}: zero variance across folds/seeds - folds may be identical")
        if len(result.get("baseline_scores") or []) < 3:
            issues.append("fewer than 3 baseline evaluations; statistical tests will be unreliable")
    return issues


REQUIRED_RESULT_KEYS = {"metric", "baseline_scores", "proposed_scores"}


def validate_result(result: Any) -> list[str]:
    """Check an experiment result against the contract. Returns a list of problems."""
    if not isinstance(result, dict):
        return ["result is not a JSON object"]
    problems = [f"missing key '{k}'" for k in REQUIRED_RESULT_KEYS if k not in result]
    for k in ("baseline_scores", "proposed_scores"):
        v = result.get(k)
        if k in result and (not isinstance(v, list) or not v or not all(isinstance(x, (int, float)) for x in v)):
            problems.append(f"'{k}' must be a non-empty list of numbers")
    return problems


def compute_reward(status: str, evaluation: dict | None, leakage: list[str] | None = None) -> float:
    """Scalar reward used for feedback between experiment iterations, in [-1, 1].

    -1.0  execution failed / no valid result
    otherwise: tanh(5 * relative_improvement), halved if not significant,
    minus 0.25 per leakage red flag (max 0.5).
    """
    if status != "success" or not evaluation:
        return -1.0
    rel = evaluation.get("relative_improvement")
    if rel is None:
        rel = evaluation.get("improvement") or 0.0
    r = math.tanh(5.0 * float(rel))
    if not evaluation.get("significant"):
        r *= 0.5
    r -= min(0.5, 0.25 * len(leakage or []))
    return round(max(-1.0, min(1.0, r)), 4)


def is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False
