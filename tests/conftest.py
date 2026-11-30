"""Test fixtures: scripted LLM, deterministic embedder, fake sandbox and literature clients.

These fakes exist only for tests; production code uses Gemini, Sentence
Transformers, Docker and the real arXiv/PubMed APIs.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from scidiscovery.config import Settings
from scidiscovery.literature import Paper
from scidiscovery.llm.base import LLMClient, LLMUnavailable, UsageRecord
from scidiscovery.rag import VectorStore
from scidiscovery.sandbox import ExecutionResult, check_code
from scidiscovery.services import Services
from scidiscovery.storage import ResearchDB

GOOD_CODE = '''import json, os
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
X, y = load_breast_cancer(return_X_y=True)
rng = np.random.default_rng(0)
base, prop = [], []
for seed in range(6):
    base.append(0.90 + 0.01 * seed / 6)
    prop.append(0.93 + 0.01 * seed / 6)
print("SCIDISCOVERY_RESULT: " + json.dumps({"metric": "accuracy", "higher_is_better": True,
      "baseline_name": "lr", "proposed_name": "lr+x", "baseline_scores": base, "proposed_scores": prop,
      "dataset": "breast_cancer", "n_samples": 569, "protocol": "6 seeds"}))
'''
BUGGY_CODE = GOOD_CODE.replace("import json, os", "import json, os\nBUG = undefined_name  # bug")


def embed_fn(texts):
    """Deterministic bag-of-words hashing embedder (no model download)."""
    out = []
    for t in texts:
        v = np.zeros(64)
        for w in re.findall(r"[a-z]+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        n = np.linalg.norm(v)
        out.append((v / n if n else v).tolist())
    return out


class ScriptedLLM(LLMClient):
    model = "scripted-test-llm"

    def __init__(self, paper_ids: list[str], available: bool = True, codegen_bug: bool = True,
                 critic_verdicts: list[str] | None = None):
        super().__init__()
        self.paper_ids = paper_ids
        self._available = available
        self.codegen_bug = codegen_bug
        self.critic_verdicts = list(critic_verdicts or ["accept"])
        self.calls: list[tuple[str, str]] = []

    @property
    def available(self):
        return self._available

    def _use(self, agent, kind):
        self.calls.append((agent, kind))
        self._report(UsageRecord(agent, self.model, 100, 50, 0.0001, 0.01, kind))

    def generate(self, prompt, *, system="", agent="", temperature=0.4):
        if not self._available:
            raise LLMUnavailable("no key")
        self._use(agent, "text")
        if "failed in the sandbox" in prompt:
            return "```python\n" + GOOD_CODE + "```"
        return "```python\n" + (BUGGY_CODE if self.codegen_bug else GOOD_CODE) + "```"

    def generate_json(self, prompt, *, system="", agent="", temperature=0.2, retries=2):
        if not self._available:
            raise LLMUnavailable("no key")
        self._use(agent, "json")
        p0 = self.paper_ids[0]
        if agent == "literature_reviewer" and "Analyse this paper" in prompt:
            return {"summary": "The paper studies X.", "methodology": "CV", "results": "improves", "conclusions": "ok",
                    "limitations": ["small datasets"], "key_contributions": ["c"], "datasets": ["d"], "metrics": ["acc"]}
        if agent == "literature_reviewer":
            return {"literature_summary": f"Prior work [{p0}] and [fake:123].",
                    "gaps": [{"title": "Calibration gap", "description": "calibration under shift is unexplored",
                              "type": "empirical", "evidence": [{"paper_id": p0, "finding": "only iid tested"}]},
                             {"title": "Ungrounded", "description": "x", "evidence": [{"paper_id": "arxiv:0000.0000"}]}]}
        if agent == "hypothesis_generator":
            return {"hypotheses": [
                {"title": "Scaling helps", "statement": "If features are scaled then accuracy increases",
                 "supporting_paper_ids": [p0], "gap_ids": ["G1"], "feasibility": 9, "evidence_strength": 6, "novelty": 5},
                {"title": "Ensembling helps", "statement": "If models are ensembled then calibration improves",
                 "supporting_paper_ids": self.paper_ids[:2], "feasibility": 7, "evidence_strength": 7, "novelty": 7},
                {"title": "Hallucinated", "statement": "nonsense", "supporting_paper_ids": ["arxiv:9999.99999"]}]}
        if agent == "code_executor":
            return {"dataset": "breast_cancer", "baseline": "logistic regression", "proposed": "scaled LR",
                    "metric": "accuracy", "higher_is_better": True, "protocol": "6 seeds", "n_evaluations": 6}
        if agent == "critic":
            v = self.critic_verdicts.pop(0) if self.critic_verdicts else "accept"
            return {"verdict": v, "methodology_assessment": "sound", "issues": [] if v == "accept" else ["use more folds"],
                    "suggestions": ["increase folds"], "supports_hypothesis": "yes", "confidence": 0.7,
                    "summary": f"critic says {v}"}
        if agent == "synthesis":
            return {"title": "Test Paper", "abstract": f"We study X [@{p0}] and cite a fake [@arxiv:1111.11111].",
                    "introduction": f"Intro [@{p0}].", "related_work": "Related.", "methods": "Methods.",
                    "results": "Accuracy was 0.935 versus 0.905, and an invented 31.41592.", "discussion": "Disc.",
                    "limitations": "Lim.", "conclusion": "Conc."}
        return {}

    def analyze_image(self, image_bytes, prompt, *, mime_type="image/png", agent=""):
        if not self._available:
            raise LLMUnavailable("no key")
        self._use(agent, "vision")
        return {"figure_type": "bar chart", "description": "bars", "interpretation": "method A beats B",
                "key_values": ["0.9"], "quality": "clear"}


class FakeSandbox:
    """Executes nothing; inspects code to emulate sandbox outcomes."""

    def __init__(self, available: bool = True):
        self._available = available
        self.runs = 0

    def status(self):
        return {"docker": self._available, "image": self._available, "detail": "fake"}

    def run(self, code: str, workdir: Path) -> ExecutionResult:
        self.runs += 1
        safety = check_code(code)
        if not safety.ok:
            return ExecutionResult(status="rejected", stderr=safety.message())
        if not self._available:
            return ExecutionResult(status="sandbox_unavailable", message="Docker sandbox unavailable (fake)")
        if "undefined_name" in code:
            return ExecutionResult(status="error", exit_code=1,
                                   stderr="NameError: name 'undefined_name' is not defined")
        line = next(l for l in code.splitlines() if "baseline_scores" in l or "SCIDISCOVERY_RESULT" in l)
        out = workdir / "output"
        out.mkdir(parents=True, exist_ok=True)
        res = {"metric": "accuracy", "higher_is_better": True, "baseline_name": "lr", "proposed_name": "lr+x",
               "baseline_scores": [0.90 + 0.01 * s / 6 for s in range(6)],
               "proposed_scores": [0.93 + 0.01 * s / 6 for s in range(6)], "dataset": "breast_cancer",
               "n_samples": 569, "protocol": "6 seeds"}
        return ExecutionResult(status="success", exit_code=0, stdout="SCIDISCOVERY_RESULT: " + json.dumps(res),
                               duration_s=0.1, result=res, artifacts=[])


def make_papers(n: int = 3) -> list[Paper]:
    return [Paper(paper_id=f"arxiv:2401.0000{i}", source="arxiv", title=f"Deep calibration study number {i}",
                  authors=[f"Alice Smith{i}", "Bob Jones"], year=2024, venue="arXiv preprint",
                  url=f"https://arxiv.org/abs/2401.0000{i}", pdf_url="",
                  abstract=f"We study calibration of classifiers in setting {i}. Results show improvements.")
            for i in range(n)]


class FakeLitClient:
    def __init__(self, papers):
        self.papers = papers

    def search(self, topic, max_results=10, **kw):
        return list(self.papers)[:max_results]


@pytest.fixture
def settings(tmp_path):
    return Settings(SCIDISCOVERY_DATA_DIR=str(tmp_path / "data"), GEMINI_API_KEY="", LATEX_ENGINE="none-engine")


@pytest.fixture
def make_services(settings, tmp_path):
    def _make(llm_available=True, sandbox_available=True, codegen_bug=True, critic_verdicts=None, pubmed_papers=None):
        papers = make_papers(3)
        llm_holder = {}

        def factory():
            llm = ScriptedLLM([p.paper_id for p in papers], llm_available, codegen_bug, critic_verdicts)
            llm_holder.setdefault("llms", []).append(llm)
            return llm

        db = ResearchDB(settings.db_path)
        store = VectorStore(settings.chroma_dir, embed_fn=embed_fn)
        svc = Services(settings=settings, db=db, store=store, sandbox=FakeSandbox(sandbox_available),
                       arxiv=FakeLitClient(papers), pubmed=FakeLitClient(pubmed_papers or []), llm_factory=factory)
        svc.test_llms = llm_holder
        return svc
    return _make
