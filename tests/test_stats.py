import math

import pytest

from scidiscovery.stats import compare_scores, compute_reward, detect_leakage, validate_result


def test_paired_comparison_detects_improvement():
    base = [0.80, 0.81, 0.79, 0.82, 0.80, 0.81, 0.80, 0.79]
    prop = [0.85, 0.86, 0.84, 0.86, 0.85, 0.87, 0.84, 0.85]
    r = compare_scores(base, prop)
    assert r["paired"] is True
    assert r["significant"] is True
    assert r["improvement"] > 0
    assert "paired_t" in r["tests"] and "wilcoxon" in r["tests"]
    lo, hi = r["diff_ci95_bootstrap"]
    assert 0 < lo < hi
    assert r["conclusion"] == "proposed significantly better"


def test_lower_is_better_sign():
    r = compare_scores([1.0, 1.1, 0.9, 1.05, 0.95], [0.5, 0.6, 0.4, 0.55, 0.45], higher_is_better=False)
    assert r["improvement"] > 0  # lower error = improvement
    assert r["relative_improvement"] > 0


def test_no_difference_not_significant():
    r = compare_scores([0.8, 0.82, 0.79, 0.81, 0.8], [0.81, 0.8, 0.8, 0.8, 0.81])
    assert r["significant"] is False


def test_unpaired_uses_welch():
    r = compare_scores([0.8, 0.82, 0.79], [0.9, 0.91, 0.92, 0.9])
    assert r["paired"] is False
    assert "welch_t" in r["tests"]


def test_zero_variance_difference_has_no_test():
    r = compare_scores([0.8, 0.8, 0.8], [0.9, 0.9, 0.9])
    assert r["primary_p_value"] is None
    assert "note" in r


def test_invalid_scores():
    with pytest.raises(ValueError):
        compare_scores([], [1.0])
    with pytest.raises(ValueError):
        compare_scores([float("nan")], [1.0])


def test_leakage_full_dataset_scaler():
    code = "X, y = load()\nscaler = StandardScaler()\nX = scaler.fit_transform(X)\nX_tr, X_te = train_test_split(X)\n"
    issues = detect_leakage(code)
    assert any("full dataset" in i for i in issues)


def test_leakage_fit_on_test():
    assert any("test data" in i for i in detect_leakage("model.fit(X_test, y_test)\n"))


def test_pipeline_code_is_clean():
    code = ("pipe = make_pipeline(StandardScaler(), LogisticRegression())\n"
            "for tr, te in StratifiedKFold(5).split(X, y):\n    pipe.fit(X[tr], y[tr])\n")
    assert detect_leakage(code) == []


def test_leakage_perfect_scores_flag():
    res = {"metric": "accuracy", "baseline_scores": [1.0, 1.0, 1.0], "proposed_scores": [1.0, 1.0, 1.0]}
    issues = detect_leakage("", res)
    assert any("near-perfect" in i for i in issues)


def test_validate_result():
    assert validate_result({"metric": "acc", "baseline_scores": [1], "proposed_scores": [2]}) == []
    assert validate_result({"metric": "acc"})
    assert validate_result("nope")
    assert validate_result({"metric": "a", "baseline_scores": [], "proposed_scores": ["x"]})


def test_reward():
    ev = compare_scores([0.8, 0.81, 0.79, 0.8, 0.82], [0.88, 0.89, 0.87, 0.9, 0.88])
    r = compute_reward("success", ev)
    assert 0 < r <= 1
    assert compute_reward("error", ev) == -1.0
    assert compute_reward("success", ev, ["leak"]) == pytest.approx(r - 0.25)
    worse = compare_scores([0.88, 0.89, 0.87, 0.9, 0.88], [0.8, 0.81, 0.79, 0.8, 0.82])
    assert compute_reward("success", worse) < 0
    assert not math.isnan(r)
