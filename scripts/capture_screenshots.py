"""Capture dashboard screenshots into docs/screenshots (dev utility).

Requires the API and dashboard running, plus `pip install playwright`.
Uses the locally installed Microsoft Edge or Chrome (no browser download).
Usage: python scripts/capture_screenshots.py RUN_ID [--url http://localhost:8501]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

SECTIONS = [
    ("1_research_workspace", "research-workspace", "Research history"),
    ("2_literature_explorer", "literature-explorer", "Papers ("),
    ("3_hypothesis_explorer", "hypothesis-explorer", "Compare"),
    ("4_experiment_monitor", "experiment-monitor", "Execution attempts"),
    ("5_agent_monitor", "agent-monitor", "Workflow timeline"),
    ("6_multimodal_explorer", "multimodal-explorer", "Interpretation"),
    ("7_research_reports", "research-reports", "Preview"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--url", default="http://localhost:8501")
    args = ap.parse_args()
    out = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="msedge")
        except Exception:
            browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, color_scheme="light")
        for name, slug, marker in SECTIONS:
            page.goto(f"{args.url}/?section={slug}&run={args.run_id}")
            page.get_by_text(marker, exact=False).first.wait_for(timeout=60000)
            page.wait_for_timeout(2500)  # charts / images settle
            page.screenshot(path=str(out / f"{name}.png"), full_page=True)
            print("saved", name)
        browser.close()


if __name__ == "__main__":
    main()
