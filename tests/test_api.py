import time

import pytest
from fastapi.testclient import TestClient

from scidiscovery.api import main as api_main
from scidiscovery.graph import ResearchRunner


@pytest.fixture
def client(make_services, tmp_path):
    svc = make_services()
    api_main.init_app_state(svc, ResearchRunner(svc, checkpoint_path=str(tmp_path / "ck.db")))
    with TestClient(api_main.app) as c:
        yield c, svc
    api_main.STATE.svc = None


def _wait(c, run_id, statuses, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = c.get(f"/runs/{run_id}").json()
        if r["status"] in statuses:
            return r
        time.sleep(0.2)
    raise AssertionError(f"timeout; last status {r['status']}")


def test_health(client):
    c, _ = client
    h = c.get("/health").json()
    assert h["status"] == "ok"
    assert set(h["components"]) == {"llm", "docker_sandbox", "latex", "vector_store"}


def test_validation_errors(client):
    c, _ = client
    assert c.post("/runs", json={"topic": "x"}).status_code == 422
    assert c.post("/runs", json={"topic": "valid topic", "params": {"sources": ["google"]}}).status_code == 422
    assert c.get("/runs/nope").status_code == 404


def test_end_to_end_via_api(client):
    c, svc = client
    r = c.post("/runs", json={"topic": "calibration study", "params": {"download_pdfs": False}})
    assert r.status_code == 202
    run_id = r.json()["run_id"]
    run = _wait(c, run_id, {"awaiting_approval", "failed"})
    assert run["status"] == "awaiting_approval"
    hyps = c.get(f"/runs/{run_id}/hypotheses").json()
    assert c.post(f"/runs/{run_id}/approve", json={"approved_ids": ["H99"]}).status_code == 422
    assert c.post(f"/runs/{run_id}/approve", json={"approved_ids": [hyps[0]["id"]]}).status_code == 202
    run = _wait(c, run_id, {"completed", "failed"})
    assert run["status"] == "completed", run.get("error")
    assert run["counts"]["papers"] == 3 and run["counts"]["experiments"] >= 1
    assert len(c.get(f"/runs/{run_id}/papers").json()) == 3
    assert c.get(f"/runs/{run_id}/events").json()
    assert c.get(f"/runs/{run_id}/usage").json()["by_agent"]
    assert c.get(f"/runs/{run_id}/search", params={"q": "calibration"}).json()
    assert c.get(f"/runs/{run_id}/report").json()["title"]
    pdf = c.get(f"/runs/{run_id}/report/pdf")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    assert b"documentclass" in c.get(f"/runs/{run_id}/report/tex").content
    # path traversal blocked
    assert c.get(f"/runs/{run_id}/file", params={"path": "../../../../etc/passwd"}).status_code in (403, 404)
    assert c.delete(f"/runs/{run_id}").status_code == 200
    assert c.get(f"/runs/{run_id}").status_code == 404
