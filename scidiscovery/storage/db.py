"""Persistent research history (SQLite).

Stores runs, papers, hypotheses, experiments, figures, agent events and LLM
usage so the dashboard can show live and historical data. JSON-valued columns
are stored as TEXT and decoded on read.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    params TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'queued',
    current_node TEXT,
    error TEXT,
    gaps TEXT DEFAULT '[]',
    literature_summary TEXT,
    critic TEXT,
    report TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS papers (
    run_id TEXT NOT NULL,
    paper_id TEXT NOT NULL,
    source TEXT,
    title TEXT,
    authors TEXT,
    year INTEGER,
    venue TEXT,
    url TEXT,
    pdf_url TEXT,
    doi TEXT,
    abstract TEXT,
    pdf_path TEXT,
    n_pages INTEGER,
    analysis TEXT,
    cite_key TEXT,
    PRIMARY KEY (run_id, paper_id)
);
CREATE TABLE IF NOT EXISTS hypotheses (
    run_id TEXT NOT NULL,
    hyp_id TEXT NOT NULL,
    data TEXT NOT NULL,
    score REAL,
    rank INTEGER,
    approved INTEGER DEFAULT 0,
    PRIMARY KEY (run_id, hyp_id)
);
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    hyp_id TEXT,
    iteration INTEGER,
    attempt INTEGER,
    status TEXT,
    code TEXT,
    stdout TEXT,
    stderr TEXT,
    exit_code INTEGER,
    duration_s REAL,
    result TEXT,
    reward REAL,
    design TEXT,
    artifacts TEXT,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS figures (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    paper_id TEXT,
    page INTEGER,
    kind TEXT,
    caption TEXT,
    image_path TEXT,
    table_md TEXT,
    analysis TEXT,
    source TEXT DEFAULT 'literature'
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    agent TEXT,
    node TEXT,
    status TEXT,
    message TEXT,
    started_at REAL,
    ended_at REAL,
    duration_s REAL
);
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    agent TEXT,
    model TEXT,
    kind TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd REAL,
    latency_s REAL,
    ts REAL
);
CREATE INDEX IF NOT EXISTS ix_events_run ON events(run_id);
CREATE INDEX IF NOT EXISTS ix_usage_run ON usage(run_id);
CREATE INDEX IF NOT EXISTS ix_exp_run ON experiments(run_id);
CREATE INDEX IF NOT EXISTS ix_fig_run ON figures(run_id);
"""

JSON_COLS = {
    "runs": {"params", "gaps", "critic", "report"},
    "papers": {"authors", "analysis"},
    "hypotheses": {"data"},
    "experiments": {"result", "design", "artifacts"},
    "figures": {"analysis"},
}


def _enc(v: Any) -> Any:
    if isinstance(v, (dict, list)):
        return json.dumps(v, default=str)
    return v


class ResearchDB:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _rows(self, table: str, sql: str, args: Iterable = ()) -> list[dict]:
        with self._conn() as c:
            rows = [dict(r) for r in c.execute(sql, tuple(args)).fetchall()]
        cols = JSON_COLS.get(table, set())
        for r in rows:
            for k in cols:
                if r.get(k):
                    try:
                        r[k] = json.loads(r[k])
                    except (TypeError, json.JSONDecodeError):
                        pass
        return rows

    def _upsert(self, table: str, data: dict) -> None:
        cols = list(data.keys())
        sql = f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
        with self._conn() as c:
            c.execute(sql, [_enc(data[k]) for k in cols])

    # ------------------------------------------------------------------ runs
    def create_run(self, topic: str, params: dict) -> str:
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        now = time.time()
        self._upsert(
            "runs",
            {"id": run_id, "topic": topic, "params": params, "status": "queued", "created_at": now, "updated_at": now},
        )
        return run_id

    def update_run(self, run_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = time.time()
        sets = ",".join(f"{k}=?" for k in fields)
        with self._conn() as c:
            c.execute(f"UPDATE runs SET {sets} WHERE id=?", [_enc(v) for v in fields.values()] + [run_id])

    def get_run(self, run_id: str) -> dict | None:
        rows = self._rows("runs", "SELECT * FROM runs WHERE id=?", [run_id])
        return rows[0] if rows else None

    def list_runs(self, limit: int = 100) -> list[dict]:
        return self._rows(
            "runs",
            "SELECT id, topic, status, current_node, error, created_at, updated_at, params FROM runs "
            "ORDER BY created_at DESC LIMIT ?",
            [limit],
        )

    def delete_run(self, run_id: str) -> None:
        with self._conn() as c:
            for t in ("papers", "hypotheses", "experiments", "figures", "events", "usage"):
                c.execute(f"DELETE FROM {t} WHERE run_id=?", [run_id])
            c.execute("DELETE FROM runs WHERE id=?", [run_id])

    # ---------------------------------------------------------------- papers
    def save_paper(self, run_id: str, paper: dict) -> None:
        allowed = {
            "paper_id", "source", "title", "authors", "year", "venue", "url", "pdf_url", "doi",
            "abstract", "pdf_path", "n_pages", "analysis", "cite_key",
        }
        row = {k: v for k, v in paper.items() if k in allowed}
        row["run_id"] = run_id
        self._upsert("papers", row)

    def get_papers(self, run_id: str) -> list[dict]:
        return self._rows("papers", "SELECT * FROM papers WHERE run_id=? ORDER BY year DESC", [run_id])

    # ------------------------------------------------------------ hypotheses
    def save_hypotheses(self, run_id: str, hyps: list[dict]) -> None:
        for h in hyps:
            self._upsert(
                "hypotheses",
                {
                    "run_id": run_id, "hyp_id": h["id"], "data": h, "score": h.get("score"),
                    "rank": h.get("rank"), "approved": int(bool(h.get("approved"))),
                },
            )

    def set_approved(self, run_id: str, hyp_ids: list[str]) -> None:
        with self._conn() as c:
            c.execute("UPDATE hypotheses SET approved=0 WHERE run_id=?", [run_id])
            for h in hyp_ids:
                c.execute("UPDATE hypotheses SET approved=1 WHERE run_id=? AND hyp_id=?", [run_id, h])

    def get_hypotheses(self, run_id: str) -> list[dict]:
        rows = self._rows("hypotheses", "SELECT * FROM hypotheses WHERE run_id=? ORDER BY rank", [run_id])
        out = []
        for r in rows:
            d = dict(r["data"]) if isinstance(r["data"], dict) else {}
            d["approved"] = bool(r["approved"])
            d["score"] = r["score"]
            d["rank"] = r["rank"]
            out.append(d)
        return out

    # ----------------------------------------------------------- experiments
    def save_experiment(self, run_id: str, exp: dict) -> str:
        exp_id = exp.get("id") or uuid.uuid4().hex[:12]
        allowed = {
            "hyp_id", "iteration", "attempt", "status", "code", "stdout", "stderr", "exit_code",
            "duration_s", "result", "reward", "design", "artifacts",
        }
        row = {k: v for k, v in exp.items() if k in allowed}
        row.update({"id": exp_id, "run_id": run_id, "created_at": exp.get("created_at", time.time())})
        self._upsert("experiments", row)
        return exp_id

    def get_experiments(self, run_id: str) -> list[dict]:
        return self._rows("experiments", "SELECT * FROM experiments WHERE run_id=? ORDER BY created_at", [run_id])

    # --------------------------------------------------------------- figures
    def save_figure(self, run_id: str, fig: dict) -> None:
        allowed = {"id", "paper_id", "page", "kind", "caption", "image_path", "table_md", "analysis", "source"}
        row = {k: v for k, v in fig.items() if k in allowed}
        row["run_id"] = run_id
        self._upsert("figures", row)

    def get_figures(self, run_id: str) -> list[dict]:
        return self._rows("figures", "SELECT * FROM figures WHERE run_id=? ORDER BY paper_id, page", [run_id])

    # ---------------------------------------------------------------- events
    def start_event(self, run_id: str, agent: str, node: str, message: str = "") -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO events (run_id, agent, node, status, message, started_at) VALUES (?,?,?,?,?,?)",
                [run_id, agent, node, "running", message, time.time()],
            )
            return int(cur.lastrowid)

    def end_event(self, event_id: int, status: str, message: str = "") -> None:
        now = time.time()
        with self._conn() as c:
            c.execute(
                "UPDATE events SET status=?, message=COALESCE(NULLIF(?, ''), message), ended_at=?, "
                "duration_s=? - started_at WHERE id=?",
                [status, message, now, now, event_id],
            )

    def log_event(self, run_id: str, agent: str, node: str, status: str, message: str) -> None:
        now = time.time()
        with self._conn() as c:
            c.execute(
                "INSERT INTO events (run_id, agent, node, status, message, started_at, ended_at, duration_s) "
                "VALUES (?,?,?,?,?,?,?,0)",
                [run_id, agent, node, status, message, now, now],
            )

    def get_events(self, run_id: str) -> list[dict]:
        return self._rows("events", "SELECT * FROM events WHERE run_id=? ORDER BY id", [run_id])

    # ----------------------------------------------------------------- usage
    def log_usage(self, run_id: str, rec) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO usage (run_id, agent, model, kind, input_tokens, output_tokens, cost_usd, latency_s, ts) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                [run_id, rec.agent, rec.model, rec.kind, rec.input_tokens, rec.output_tokens, rec.cost_usd,
                 rec.latency_s, time.time()],
            )

    def get_usage(self, run_id: str | None = None) -> list[dict]:
        if run_id:
            return self._rows("usage", "SELECT * FROM usage WHERE run_id=? ORDER BY id", [run_id])
        return self._rows("usage", "SELECT * FROM usage ORDER BY id")

    def usage_summary(self, run_id: str | None = None) -> list[dict]:
        where, args = ("WHERE run_id=?", [run_id]) if run_id else ("", [])
        return self._rows(
            "usage",
            f"SELECT agent, COUNT(*) AS calls, SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens, "
            f"SUM(cost_usd) AS cost_usd, AVG(latency_s) AS avg_latency_s FROM usage {where} GROUP BY agent",
            args,
        )
