"""PubMed E-utilities client. Docs: https://www.ncbi.nlm.nih.gov/books/NBK25501/

Open-access full text PDFs are resolved through Europe PMC when the record has
a PMCID; otherwise only the abstract is available.
"""
from __future__ import annotations

import logging
import xml.etree.ElementTree as ET

from .http import RateLimitedSession
from .models import Paper

log = logging.getLogger(__name__)

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def parse_efetch(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    out: list[Paper] = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID", "").strip()
        a = art.find(".//MedlineCitation/Article")
        if a is None or not pmid:
            continue
        title = " ".join("".join(a.find("ArticleTitle").itertext()).split()) if a.find("ArticleTitle") is not None else ""
        parts = []
        for at in a.findall(".//Abstract/AbstractText"):
            txt = " ".join("".join(at.itertext()).split())
            label = at.get("Label")
            parts.append(f"{label}: {txt}" if label else txt)
        abstract = " ".join(parts)
        authors = []
        for au in a.findall(".//AuthorList/Author"):
            last, fore = au.findtext("LastName", ""), au.findtext("ForeName", "")
            if last:
                authors.append(f"{fore} {last}".strip())
            elif au.findtext("CollectiveName"):
                authors.append(au.findtext("CollectiveName"))
        year = None
        for path in (".//JournalIssue/PubDate/Year", ".//ArticleDate/Year", ".//JournalIssue/PubDate/MedlineDate"):
            v = a.findtext(path) or ""
            if v[:4].isdigit():
                year = int(v[:4])
                break
        venue = a.findtext(".//Journal/Title", "") or ""
        doi, pmcid = "", ""
        for aid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi":
                doi = (aid.text or "").strip()
            elif aid.get("IdType") == "pmc":
                pmcid = (aid.text or "").strip()
        pdf_url = (
            f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf" if pmcid else ""
        )
        out.append(
            Paper(
                paper_id=f"pubmed:{pmid}",
                source="pubmed",
                title=title,
                authors=authors,
                year=year,
                venue=venue,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                pdf_url=pdf_url,
                doi=doi,
                abstract=abstract,
            )
        )
    return out


class PubMedClient:
    def __init__(self, api_key: str = "", email: str = "", session: RateLimitedSession | None = None) -> None:
        self.api_key = api_key
        self.email = email
        self.http = session or RateLimitedSession(min_interval_s=0.15 if api_key else 0.4)

    def _params(self, **kw) -> dict:
        p = {"tool": "scidiscovery", **kw}
        if self.api_key:
            p["api_key"] = self.api_key
        if self.email:
            p["email"] = self.email
        return p

    def search(self, topic: str, max_results: int = 10, open_access_only: bool = False) -> list[Paper]:
        term = topic + (" AND free full text[filter]" if open_access_only else "")
        log.info("PubMed search: %s", term)
        r = self.http.get(
            f"{EUTILS}/esearch.fcgi",
            params=self._params(db="pubmed", term=term, retmax=int(max_results), retmode="json", sort="relevance"),
        )
        ids = r.json().get("esearchresult", {}).get("idlist", [])
        if not ids:
            return []
        r = self.http.get(
            f"{EUTILS}/efetch.fcgi", params=self._params(db="pubmed", id=",".join(ids), retmode="xml")
        )
        papers = parse_efetch(r.text)
        log.info("PubMed returned %d papers", len(papers))
        return papers
