"""Integration tests for the full LangGraph pipeline with scripted LLM and fake sandbox."""
from pathlib import Path

import pytest

from scidiscovery.graph import ResearchRunner


def _runner(svc, tmp_path):
    return ResearchRunner(svc, checkpoint_path=str(tmp_path / "ckpt.db"))


def test_full_pipeline_with_approval_interrupt_and_resume(make_services, tmp_path):
    svc = make_services()
    runner = _runner(svc, tmp_path)
    run_id = runner.create("calibration of classifiers", {"download_pdfs": False, "max_experiments": 1})
    res = runner.execute(run_id)
    assert res["status"] == "awaiting_approval", res
    run = svc.db.get_run(run_id)
    assert run["status"] == "awaiting_approval"

    hyps = svc.db.get_hypotheses(run_id)
    # hallucinated hypothesis (unknown paper id) is dropped
    assert len(hyps) == 2 and all(h["supporting_paper_ids"] for h in hyps)
    assert [h["rank"] for h in hyps] == [1, 2]
    gaps = run["gaps"]
    assert len(gaps) == 1 and gaps[0]["evidence"][0]["paper_id"].startswith("arxiv:")
    assert "fake:123" not in run["literature_summary"]

    # resume with user approval (a *new* runner proves checkpoint persistence)
    runner2 = _runner(svc, tmp_path)
    res = runner2.resume(run_id, [hyps[1]["id"]])
    assert res["status"] == "completed", res

    exps = svc.db.get_experiments(run_id)
    # first attempt has a bug -> auto-debug -> success
    assert [e["status"] for e in exps] == ["error", "success"]
    assert exps[0]["reward"] == -1.0 and exps[1]["reward"] > 0

    run = svc.db.get_run(run_id)
    outcome = run["critic"][0]
    assert outcome["hyp_id"] == hyps[1]["id"]
    st = outcome["evaluation"]["statistics"]
    assert st["significant"] and st["improvement"] > 0
    rep = run["report"]
    assert Path(rep["files"]["tex_path"]).exists() and Path(rep["files"]["pdf_path"]).exists()
    integ = rep["integrity"]
    assert integ["experiments_executed"] is True
    assert integ["dropped_invalid_citations"] >= 1
    assert "31.41592" in integ["unverified_numbers"]
    tex = Path(rep["files"]["tex_path"]).read_text()
    assert "1111.11111" not in tex and r"\cite{" in tex

    nodes = [e["node"] for e in svc.db.get_events(run_id)]
    for n in ("literature_search", "rag_indexing", "hypothesis_approval", "auto_debug",
              "statistical_evaluation", "critic_review", "synthesis"):
        assert n in nodes
    usage = svc.db.usage_summary(run_id)
    assert {u["agent"] for u in usage} >= {"literature_reviewer", "hypothesis_generator", "code_executor",
                                          "critic", "synthesis"}


def test_auto_approve_and_critic_revision_loop(make_services, tmp_path):
    svc = make_services(codegen_bug=False, critic_verdicts=["revise", "accept"])
    runner = _runner(svc, tmp_path)
    run_id = runner.create("topic x", {"download_pdfs": False, "auto_approve": True, "max_revisions": 1})
    res = runner.execute(run_id)
    assert res["status"] == "completed", res
    exps = svc.db.get_experiments(run_id)
    assert [e["iteration"] for e in exps] == [0, 1]  # revision produced a second iteration
    outcome = svc.db.get_run(run_id)["critic"][0]
    assert outcome["iterations"] == 2 and outcome["review"]["verdict"] == "accept"


def test_sandbox_unavailable_is_reported_honestly(make_services, tmp_path):
    svc = make_services(sandbox_available=False, codegen_bug=False)
    runner = _runner(svc, tmp_path)
    run_id = runner.create("topic y", {"download_pdfs": False, "auto_approve": True})
    res = runner.execute(run_id)
    assert res["status"] == "completed"
    exps = svc.db.get_experiments(run_id)
    assert len(exps) == 1 and exps[0]["status"] == "sandbox_unavailable"  # no debug retries for infra issues
    run = svc.db.get_run(run_id)
    assert run["critic"][0]["evaluation"]["evaluable"] is False
    assert run["report"]["integrity"]["experiments_executed"] is False


def test_llm_unavailable_degrades_gracefully(make_services, tmp_path):
    svc = make_services(llm_available=False)
    runner = _runner(svc, tmp_path)
    run_id = runner.create("topic z", {"download_pdfs": False})
    res = runner.execute(run_id)
    assert res["status"] == "completed"
    assert any("LLM unavailable" in e for e in res["errors"])
    papers = svc.db.get_papers(run_id)
    assert papers and papers[0]["analysis"]["evidence_level"] == "extractive fallback"
    assert svc.db.get_hypotheses(run_id) == []
    run = svc.db.get_run(run_id)
    assert run["report"]["integrity"]["llm_generated_prose"] is False
    assert Path(run["report"]["files"]["pdf_path"]).exists()


def test_no_papers_fails_cleanly(make_services, tmp_path):
    svc = make_services()
    svc.arxiv.papers = []
    runner = _runner(svc, tmp_path)
    run_id = runner.create("nothing", {"download_pdfs": False})
    res = runner.execute(run_id)
    assert res["status"] == "failed" and "no papers found" in " ".join(res["errors"])


def test_resume_requires_waiting_state(make_services, tmp_path):
    svc = make_services(codegen_bug=False)
    runner = _runner(svc, tmp_path)
    run_id = runner.create("topic", {"download_pdfs": False, "auto_approve": True})
    runner.execute(run_id)
    with pytest.raises(ValueError):
        runner.resume(run_id, ["H1"])


def test_invalid_topic():
    from scidiscovery.graph.workflow import ResearchRunner as R
    with pytest.raises(ValueError):
        R.create(type("X", (), {"svc": None})(), "a")
