"""Live integration tests against real external services.

Run explicitly:  pytest -m live
They are skipped by default and when the relevant credential/service is missing.
"""
import pytest

from scidiscovery.config import get_settings

pytestmark = pytest.mark.live


def test_arxiv_live():
    from scidiscovery.literature import ArxivClient
    papers = ArxivClient().search("probability calibration gradient boosting", max_results=3)
    assert papers and papers[0].paper_id.startswith("arxiv:") and papers[0].abstract


def test_pubmed_live():
    from scidiscovery.literature import PubMedClient
    s = get_settings()
    papers = PubMedClient(s.ncbi_api_key).search("sepsis machine learning prediction", max_results=3)
    assert papers and papers[0].paper_id.startswith("pubmed:")


def test_gemini_live():
    from scidiscovery.llm import GeminiClient
    s = get_settings()
    if not s.gemini_api_key:
        pytest.skip("GEMINI_API_KEY not set")
    llm = GeminiClient.from_settings(s)
    out = llm.generate_json('Return JSON {"ok": true, "n": 3}', agent="test")
    assert out.get("ok") is True


def test_docker_sandbox_live(tmp_path):
    from scidiscovery.sandbox import DockerSandbox
    from .conftest import GOOD_CODE
    sb = DockerSandbox.from_settings(get_settings())
    if not sb.available():
        pytest.skip("Docker sandbox not available")
    res = sb.run(GOOD_CODE, tmp_path)
    assert res.status == "success" and res.result["metric"] == "accuracy"
    net = sb.run("import json\ntry:\n    import urllib.request as u\nexcept Exception: pass\n"
                 "print('SCIDISCOVERY_RESULT: {}')", tmp_path / "n")
    assert net.status == "rejected"
