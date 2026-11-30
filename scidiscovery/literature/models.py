"""Paper metadata model and citation-key helpers."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class Paper:
    paper_id: str               # e.g. "arxiv:2401.01234" or "pubmed:38123456"
    source: str                 # arxiv | pubmed
    title: str
    authors: list[str] = field(default_factory=list)
    year: Optional[int] = None
    venue: str = ""
    url: str = ""
    pdf_url: str = ""
    doi: str = ""
    abstract: str = ""
    pdf_path: str = ""
    n_pages: int = 0
    cite_key: str = ""
    analysis: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def make_cite_key(paper: Paper | dict, existing: set[str] | None = None) -> str:
    """Deterministic BibTeX-style key: lastname + year + first title word."""
    p = paper if isinstance(paper, dict) else paper.to_dict()
    authors = p.get("authors") or []
    last = "anon"
    if authors:
        last = authors[0].split(",")[0].split()[-1] if "," not in authors[0] else authors[0].split(",")[0]
    last = re.sub(r"[^a-z]", "", _ascii(last).lower()) or "anon"
    word = "paper"
    for w in re.findall(r"[A-Za-z]+", _ascii(p.get("title") or "")):
        if len(w) > 3 and w.lower() not in {"with", "from", "towards", "toward", "using", "via", "this", "that"}:
            word = w.lower()
            break
    key = f"{last}{p.get('year') or 'nd'}{word}"
    if existing is not None:
        base, i = key, 1
        while key in existing:
            i += 1
            key = f"{base}{chr(ord('a') + i - 2)}"
        existing.add(key)
    return key
