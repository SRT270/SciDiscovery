"""FastAPI backend: starts/resumes research runs and serves live run data."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, field_validator

from .. import __version__
from ..config import get_settings
from ..graph import DEFAULT_PARAMS, ResearchRunner
from ..logging_setup import setup_logging
from ..reports.latex import find_latex_engine
from ..services import Services, get_services

log = logging.getLogger(__name__)


class RunParams(BaseModel):
    sources: list[str] = Field(default_factory=lambda: list(DEFAULT_PARAMS["sources"]))
    max_papers: int = Field(DEFAULT_PARAMS["max_papers"], ge=1, le=50)
    download_pdfs: bool = DEFAULT_PARAMS["download_pdfs"]
    max_pdfs: int = Field(DEFAULT_PARAMS["max_pdfs"], ge=0, le=20)
    analyze_figures: bool = DEFAULT_PARAMS["analyze_figures"]
    max_figures: int = Field(DEFAULT_PARAMS["max_figures"], ge=0, le=40)
    max_figures_per_paper: int = Field(DEFAULT_PARAMS["max_figures_per_paper"], ge=0, le=10)
    n_hypotheses: int = Field(DEFAULT_PARAMS["n_hypotheses"], ge=1, le=8)
    auto_approve: bool = DEFAULT_PARAMS["auto_approve"]
    max_experiments: int = Field(DEFAULT_PARAMS["max_experiments"], ge=1, le=4)
    max_debug_retries: int = Field(DEFAULT_PARAMS["max_debug_retries"], ge=0, le=6)
    max_revisions: int = Field(DEFAULT_PARAMS["max_revisions"], ge=0, le=3)

    @field_validator("sources")
    @classmethod
    def _sources(cls, v):
        v = [s.lower() for s in v if s.lower() in {"arxiv", "pubmed"}]
        if not v:
            raise ValueError("at least one of 'arxiv', 'pubmed' is required")
        return v


class RunRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=300)
    params: RunParams = Field(default_factory=RunParams)


class ApprovalRequest(BaseModel):
    approved_ids: list[str] = Field(..., min_length=1)


class AppState:
    svc: Optional[Services] = None
    runner: Optional[ResearchRunner] = None
    pool: Optional[ThreadPoolExecutor] = None


STATE = AppState()


def init_app_state(svc: Services | None = None, runner: ResearchRunner | None = None) -> None:
    STATE.svc = svc or get_services()
    STATE.runner = runner or ResearchRunner(STATE.svc)
    STATE.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="run")
    # runs that were mid-flight when the server stopped cannot continue their thread
    for r in STATE.svc.db.list_runs(1000):
        if r["status"] in {"running", "queued"}:
            STATE.svc.db.update_run(r["id"], status="interrupted",
                                    error="server restarted while the run was executing")


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(get_settings().log_level)
    if STATE.svc is None:
        init_app_state()
    yield
    if STATE.pool:
        STATE.pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="SciDiscovery API", version=__version__, lifespan=lifespan)


def _svc() -> Services:
    if STATE.svc is None:
        init_app_state()
    return STATE.svc


def _run_or_404(run_id: str) -> dict:
    run = _svc().db.get_run(run_id)
    if not run:
        raise HTTPException(404, f"run {run_id} not found")
    return run


# ----------------------------------------------------------------- system
@app.get("/health")
def health():
    svc = _svc()
    llm = svc.llm_factory()
    sb = svc.sandbox.status()
    engine = find_latex_engine(svc.settings.latex_engine)
    return {
        "status": "ok", "version": __version__,
        "components": {
            "llm": {"available": llm.available, "model": getattr(llm, "model", None)},
            "docker_sandbox": sb,
            "latex": {"available": bool(engine), "engine": engine,
                      "fallback": "PyMuPDF HTML renderer" if not engine else None},
            "vector_store": {"available": True, "documents": svc.store.count()},
        },
    }


@app.get("/workflow/graph")
def workflow_graph():
    return {"mermaid": STATE.runner.mermaid() if STATE.runner else ""}


@app.get("/defaults")
def defaults():
    return DEFAULT_PARAMS


# ------------------------------------------------------------------- runs
@app.post("/runs", status_code=202)
def create_run(req: RunRequest):
    runner = STATE.runner
    run_id = runner.create(req.topic, req.params.model_dump())
    STATE.pool.submit(runner.execute, run_id)
    return {"run_id": run_id, "status": "queued"}


@app.get("/runs")
def list_runs(limit: int = Query(50, ge=1, le=500)):
    return _svc().db.list_runs(limit)


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    run = _run_or_404(run_id)
    db = _svc().db
    run["counts"] = {
        "papers": len(db.get_papers(run_id)), "hypotheses": len(db.get_hypotheses(run_id)),
        "experiments": len(db.get_experiments(run_id)), "figures": len(db.get_figures(run_id)),
    }
    return run


@app.delete("/runs/{run_id}")
def delete_run(run_id: str):
    run = _run_or_404(run_id)
    if run["status"] == "running":
        raise HTTPException(409, "cannot delete a running run")
    svc = _svc()
    svc.db.delete_run(run_id)
    try:
        svc.store.delete_run(run_id)
    except Exception as e:  # vector cleanup is best-effort
        log.warning("vector cleanup failed: %s", e)
    return {"deleted": run_id}


@app.post("/runs/{run_id}/approve", status_code=202)
def approve(run_id: str, req: ApprovalRequest):
    run = _run_or_404(run_id)
    if run["status"] != "awaiting_approval":
        raise HTTPException(409, f"run is '{run['status']}', not awaiting approval")
    known = {h["id"] for h in _svc().db.get_hypotheses(run_id)}
    bad = [i for i in req.approved_ids if i not in known]
    if bad:
        raise HTTPException(422, f"unknown hypothesis ids: {bad}")
    _svc().db.update_run(run_id, status="running")
    STATE.pool.submit(STATE.runner.resume, run_id, req.approved_ids)
    return {"run_id": run_id, "status": "resuming", "approved_ids": req.approved_ids}


@app.get("/runs/{run_id}/papers")
def papers(run_id: str):
    _run_or_404(run_id)
    return _svc().db.get_papers(run_id)


@app.get("/runs/{run_id}/hypotheses")
def hypotheses(run_id: str):
    _run_or_404(run_id)
    return _svc().db.get_hypotheses(run_id)


@app.get("/runs/{run_id}/experiments")
def experiments(run_id: str):
    _run_or_404(run_id)
    return _svc().db.get_experiments(run_id)


@app.get("/runs/{run_id}/figures")
def figures(run_id: str):
    _run_or_404(run_id)
    return _svc().db.get_figures(run_id)


@app.get("/runs/{run_id}/events")
def events(run_id: str):
    _run_or_404(run_id)
    return _svc().db.get_events(run_id)


@app.get("/runs/{run_id}/usage")
def usage(run_id: str):
    _run_or_404(run_id)
    db = _svc().db
    return {"records": db.get_usage(run_id), "by_agent": db.usage_summary(run_id)}


@app.get("/usage")
def usage_all():
    return {"by_agent": _svc().db.usage_summary()}


@app.get("/runs/{run_id}/search")
def search(run_id: str, q: str = Query(..., min_length=2), k: int = Query(8, ge=1, le=30),
           kind: Optional[str] = Query(None, pattern="^(abstract|chunk|figure)$")):
    _run_or_404(run_id)
    return _svc().store.query(q, k=k, run_id=run_id, kind=kind)


# ------------------------------------------------------------------ files
def _safe_path(run_id: str, path: str) -> Path:
    base = (_svc().settings.resolved_data_dir / "runs" / run_id).resolve()
    p = Path(path)
    p = (p if p.is_absolute() else base / p).resolve()
    if base not in p.parents and p != base:
        raise HTTPException(403, "path outside run directory")
    if not p.is_file():
        raise HTTPException(404, "file not found")
    return p


@app.get("/runs/{run_id}/file")
def get_file(run_id: str, path: str):
    _run_or_404(run_id)
    return FileResponse(_safe_path(run_id, path))


@app.get("/runs/{run_id}/report")
def report(run_id: str):
    run = _run_or_404(run_id)
    if not run.get("report"):
        raise HTTPException(404, "report not generated yet")
    return run["report"]


@app.get("/runs/{run_id}/report/{fmt}")
def report_file(run_id: str, fmt: str):
    run = _run_or_404(run_id)
    files = (run.get("report") or {}).get("files") or {}
    key = {"pdf": "pdf_path", "tex": "tex_path", "html": "html_path"}.get(fmt)
    if not key or not files.get(key):
        raise HTTPException(404, f"{fmt} report not available")
    p = _safe_path(run_id, files[key])
    if fmt == "html":
        return HTMLResponse(p.read_text(encoding="utf-8"))
    media = {"pdf": "application/pdf", "tex": "application/x-tex"}[fmt]
    return FileResponse(p, media_type=media, filename=f"scidiscovery_{run_id}.{fmt}")


def main() -> None:
    import uvicorn

    s = get_settings()
    uvicorn.run("scidiscovery.api.main:app", host=s.api_host, port=s.api_port, reload=False)


if __name__ == "__main__":
    main()
