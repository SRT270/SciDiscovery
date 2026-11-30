"""Command-line interface.

  python -m scidiscovery.cli health
  python -m scidiscovery.cli run "topic" [--auto-approve] [--max-papers 8] ...
  python -m scidiscovery.cli approve RUN_ID H1 [H2 ...]
  python -m scidiscovery.cli build-sandbox
  python -m scidiscovery.cli graph
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import get_settings
from .logging_setup import setup_logging


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scidiscovery")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    sub.add_parser("build-sandbox")
    sub.add_parser("graph")
    r = sub.add_parser("run")
    r.add_argument("topic")
    r.add_argument("--auto-approve", action="store_true")
    r.add_argument("--max-papers", type=int, default=10)
    r.add_argument("--max-pdfs", type=int, default=5)
    r.add_argument("--max-figures", type=int, default=10)
    r.add_argument("--n-hypotheses", type=int, default=4)
    r.add_argument("--max-experiments", type=int, default=1)
    r.add_argument("--sources", default="arxiv,pubmed")
    a = sub.add_parser("approve")
    a.add_argument("run_id")
    a.add_argument("hyp_ids", nargs="+")
    args = ap.parse_args(argv)

    setup_logging(get_settings().log_level)
    from .services import get_services

    svc = get_services()
    if args.cmd == "health":
        from .reports.latex import find_latex_engine

        print(json.dumps({"llm_available": svc.llm_factory().available, "sandbox": svc.sandbox.status(),
                          "latex_engine": find_latex_engine(svc.settings.latex_engine),
                          "vector_docs": svc.store.count()}, indent=2))
        return 0
    if args.cmd == "build-sandbox":
        ok, out = svc.sandbox.build_image()
        print(out)
        return 0 if ok else 1

    from .graph import ResearchRunner

    runner = ResearchRunner(svc)
    if args.cmd == "graph":
        print(runner.mermaid())
        return 0
    if args.cmd == "run":
        params = {"auto_approve": args.auto_approve, "max_papers": args.max_papers, "max_pdfs": args.max_pdfs,
                  "max_figures": args.max_figures, "n_hypotheses": args.n_hypotheses,
                  "max_experiments": args.max_experiments, "sources": args.sources.split(",")}
        run_id = runner.create(args.topic, params)
        print(f"run_id: {run_id}")
        res = runner.execute(run_id)
    else:
        res = runner.resume(args.run_id, args.hyp_ids)
    print(json.dumps(res, indent=2))
    if res["status"] == "awaiting_approval":
        for h in svc.db.get_hypotheses(res["run_id"]):
            print(f"  {h['id']} (score {h['score']}): {h['title']}")
        print(f"Approve with: python -m scidiscovery.cli approve {res['run_id']} H1")
    return 0 if res["status"] in {"completed", "awaiting_approval"} else 1


if __name__ == "__main__":
    sys.exit(main())
