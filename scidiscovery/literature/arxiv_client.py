"""arXiv API client (Atom feed). Docs: https://info.arxiv.org/help/api/user-manual.html"""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from urllib.parse import quote

from .http import RateLimitedSession
from .models import Paper

log = logging.getLogger(__name__)

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def build_query(topic: str) -> str:
    """Turn a free-text topic into an arXiv search query (AND of significant terms)."""
    words = [w for w in re.findall(r"[A-Za-z0-9\-]+", topic) if len(w) > 2]
    stop = {"the", "and", "for", "with", "from", "into", "using", "based", "via", "on", "of", "in"}
    terms = [w for w in words if w.lower() not in stop][:8]
    if not terms:
        return f"all:{quote(topic)}"
    return "+AND+".join(f"all:{quote(t)}" for t in terms)


def parse_feed(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers: list[Paper] = []
    for e in root.findall("a:entry", NS):
        raw_id = (e.findtext("a:id", "", NS) or "").strip()
        if not raw_id or "api/errors" in raw_id:
            continue
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1]
        arxiv_id = re.sub(r"v\d+$", "", arxiv_id)
        title = " ".join((e.findtext("a:title", "", NS) or "").split())
        abstract = " ".join((e.findtext("a:summary", "", NS) or "").split())
        authors = [" ".join((a.findtext("a:name", "", NS) or "").split()) for a in e.findall("a:author", NS)]
        published = e.findtext("a:published", "", NS) or ""
        year = int(published[:4]) if published[:4].isdigit() else None
        pdf_url = ""
        for link in e.findall("a:link", NS):
            if link.get("title") == "pdf" or link.get("type") == "application/pdf":
                pdf_url = link.get("href", "")
        if not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
        pdf_url = pdf_url.replace("http://", "https://")
        doi = e.findtext("arxiv:doi", "", NS) or ""
        venue = e.findtext("arxiv:journal_ref", "", NS) or "arXiv preprint"
        cat = e.find("arxiv:primary_category", NS)
        if venue == "arXiv preprint" and cat is not None:
            venue = f"arXiv preprint ({cat.get('term')})"
        papers.append(
            Paper(
                paper_id=f"arxiv:{arxiv_id}",
                source="arxiv",
                title=title,
                authors=authors,
                year=year,
                venue=" ".join(venue.split()),
                url=f"https://arxiv.org/abs/{arxiv_id}",
                pdf_url=pdf_url,
                doi=doi,
                abstract=abstract,
            )
        )
    return papers


class ArxivClient:
    def __init__(self, session: RateLimitedSession | None = None) -> None:
        # arXiv asks for at most one request every 3 seconds
        self.http = session or RateLimitedSession(min_interval_s=3.0)

    def search(self, topic: str, max_results: int = 10) -> list[Paper]:
        url = f"{API}?search_query={build_query(topic)}&start=0&max_results={int(max_results)}&sortBy=relevance"
        log.info("arXiv search: %s", topic)
        r = self.http.get(url)
        papers = parse_feed(r.text)
        log.info("arXiv returned %d papers", len(papers))
        return papers
