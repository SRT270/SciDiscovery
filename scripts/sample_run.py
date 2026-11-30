"""Sample end-to-end research run (real arXiv/PubMed/Gemini; Docker if available).

Runs the pipeline to the approval checkpoint, approves the top-ranked
hypothesis on the user's behalf (as a scripted stand-in for clicking Approve
in the dashboard), resumes, and writes docs/SAMPLE_RUN.md summarising every stage.

Usage: python scripts/sample_run.py ["topic"]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scidiscovery.config import get_settings  # noqa: E402
from scidiscovery.graph import ResearchRunner  # noqa: E402
from scidiscovery.logging_setup import setup_logging  # noqa: E402
from scidiscovery.services import get_services  # noqa: E402

TOPIC = "probability calibration of machine learning classifiers for clinical risk prediction"


def main() -> int:
    topic = sys.argv[1] if len(sys.argv) > 1 else TOPIC
    setup_logging(get_settings().log_level)
    svc = get_services()
    runner = ResearchRunner(svc)
    params = {"max_papers": 8, "max_pdfs": 4, "max_figures": 6, "max_figures_per_paper": 3,
              "n_hypotheses": 3, "max_experiments": 1, "max_debug_retries": 3, "max_revisions": 1}
    t0 = time.time()
    run_id = runner.create(topic, params)
    print(f"run_id={run_id}")
    res = runner.execute(run_id)
    print("phase 1:", res["status"])
    approved = []
    if res["status"] == "awaiting_approval":
        hyps = svc.db.get_hypotheses(run_id)
        approved = [hyps[0]["id"]]
        print("approving", approved, "-", hyps[0]["title"])
        res = runner.resume(run_id, approved)
        print("phase 2:", res["status"])
    elapsed = time.time() - t0

    db = svc.db
    run = db.get_run(run_id)
    papers, hyps = db.get_papers(run_id), db.get_hypotheses(run_id)
    exps, figs, events = db.get_experiments(run_id), db.get_figures(run_id), db.get_events(run_id)
    usage = db.usage_summary(run_id)
    L = [f"# Sample end-to-end run", "",
         f"- **Topic:** {topic}", f"- **Run ID:** `{run_id}`", f"- **Final status:** `{run['status']}`",
         f"- **Wall time:** {elapsed / 60:.1f} min", f"- **Sandbox:** {svc.sandbox.status()['detail']}",
         f"- **Approved (scripted stand-in for the dashboard Approve button):** {approved}", "",
         "## Workflow trace", "", "| # | agent | node | status | duration (s) | message |", "|---|---|---|---|---|---|"]
    for i, e in enumerate(events, 1):
        msg = (e.get("message") or "").replace("|", "/").replace("\n", " ")[:140]
        L.append(f"| {i} | {e['agent']} | {e['node']} | {e['status']} | {e.get('duration_s') or 0:.1f} | {msg} |")
    L += ["", f"## Literature ({len(papers)} papers, {sum(1 for p in papers if p.get('pdf_path'))} full-text PDFs, "
              f"{len(figs)} figures/tables)", ""]
    for p in papers:
        L.append(f"- `{p['paper_id']}` {p['title']} ({p.get('year')}) — {p['url']}")
    L += ["", "## Research gaps", ""]
    for g in run.get("gaps") or []:
        L.append(f"- **{g['id']} {g['title']}** — {g['description']} (evidence: "
                 + ", ".join(e["paper_id"] for e in g["evidence"]) + ")")
    L += ["", "## Hypotheses", "", "| id | title | feas. | evid. | nov. | score | approved |", "|---|---|---|---|---|---|---|"]
    for h in hyps:
        s = h["scores"]
        L.append(f"| {h['id']} | {h['title']} | {s['feasibility']} | {s['evidence']} | {s['novelty']} | {h['score']} | {h['approved']} |")
    L += ["", "## Figure analysis (vision model)", ""]
    for f in figs[:6]:
        a = f.get("analysis") or {}
        L.append(f"- `{f['paper_id']}` p.{f['page']} {f['kind']}: {(f.get('caption') or '')[:100]} → "
                 f"{a.get('interpretation') or a.get('error') or 'not analysed'}")
    L += ["", "## Experiments", "", "| attempt | status | reward | duration (s) |", "|---|---|---|---|"]
    for e in exps:
        L.append(f"| {e['id']} | {e['status']} | {e['reward']} | {e['duration_s']} |")
    for o in run.get("critic") or []:
        L += ["", f"### Critic outcome for {o['hyp_id']}", "", "```json",
              json.dumps({"evaluation": o.get("evaluation"), "review": o.get("review")}, indent=1, default=str)[:6000],
              "```"]
    rep = run.get("report") or {}
    L += ["", "## Report", "", "```json", json.dumps(rep, indent=1, default=str)[:3000], "```", "",
          "## LLM usage", "", "| agent | calls | input tok | output tok | cost USD |", "|---|---|---|---|---|"]
    for u in usage:
        L.append(f"| {u['agent']} | {u['calls']} | {u['input_tokens']} | {u['output_tokens']} | {u['cost_usd']:.4f} |")
    if run.get("error"):
        L += ["", "## Errors / warnings recorded", "", "```", run["error"], "```"]
    out = ROOT / "docs" / "SAMPLE_RUN.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {out}")
    return 0 if run["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
