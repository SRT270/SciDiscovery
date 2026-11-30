"""Helpers shared by agents."""
from __future__ import annotations

import json
import re

GROUNDING_RULES = """Grounding rules (mandatory):
- Use ONLY the papers, evidence and results provided below. Never invent papers, authors, numbers or findings.
- Refer to papers only by the exact paper_id values given (e.g. "arxiv:2401.01234", "pubmed:3812345").
- If the evidence is insufficient for a claim, say so explicitly instead of guessing."""


def truncate(text: str | None, n: int) -> str:
    text = text or ""
    return text if len(text) <= n else text[: n - 3] + "..."


def first_sentences(text: str, n: int = 3) -> str:
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return " ".join(parts[:n])


def as_json(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, default=str)


def valid_ids(ids, allowed: set[str]) -> list[str]:
    if not isinstance(ids, list):
        ids = [ids] if ids else []
    return [i for i in ids if isinstance(i, str) and i in allowed]


def clamp_score(v, lo: float = 0, hi: float = 10, default: float = 5.0) -> float:
    try:
        return float(max(lo, min(hi, float(v))))
    except (TypeError, ValueError):
        return default


def strip_code_fences(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip() + "\n"
