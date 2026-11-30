"""Vision-language analysis of extracted figures and tables (Gemini vision by default).

Any LLMClient implementing ``analyze_image`` can be plugged in (e.g. a LLaVA
server); the analyzer only depends on that interface.
"""
from __future__ import annotations

import logging
from pathlib import Path

from ..llm.base import LLMClient, LLMError

log = logging.getLogger(__name__)

PROMPT = """You are analysing a {kind} extracted from page {page} of the scientific paper
"{title}".
Caption text found near it (may be empty or noisy): "{caption}"

Describe ONLY what is visible. Do not invent numbers you cannot read.
Return JSON:
{{
  "figure_type": "line chart | bar chart | scatter plot | table | diagram | image | other",
  "description": "what the figure shows (axes, series, units, layout)",
  "interpretation": "the scientific takeaway the figure supports, hedged if unclear",
  "key_values": ["specific readable values or trends, only if legible"],
  "relevance": "how this figure relates to the paper's main claim",
  "quality": "clear | partially legible | illegible"
}}"""


class FigureAnalyzer:
    def __init__(self, llm: LLMClient, max_bytes: int = 4 * 1024 * 1024) -> None:
        self.llm = llm
        self.max_bytes = max_bytes

    def analyze(self, image_path: str, *, kind: str, page: int, caption: str, title: str) -> dict:
        p = Path(image_path)
        if not p.exists():
            return {"error": "image file missing"}
        data = p.read_bytes()
        if len(data) > self.max_bytes:
            return {"error": "image too large for analysis"}
        prompt = PROMPT.format(kind=kind, page=page, caption=(caption or "")[:500].replace('"', "'"),
                               title=title.replace('"', "'"))
        try:
            res = self.llm.analyze_image(data, prompt, mime_type="image/png", agent="literature_reviewer")
            if not isinstance(res, dict):
                return {"error": "unexpected response format"}
            return res
        except LLMError as e:
            log.warning("figure analysis failed for %s: %s", p.name, e)
            return {"error": str(e)[:300]}
