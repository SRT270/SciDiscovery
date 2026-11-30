"""Agent 1 - Literature Reviewer.

search -> download & extract PDFs (text, sections, figures, tables) -> vision
analysis of figures -> RAG indexing -> per-paper structured analysis ->
research-gap identification grounded in retrieved evidence.
"""
from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..literature import Paper, make_cite_key
from ..literature.pdf import chunk_text, download_pdf, extract_document
from ..llm.base import LLMError, LLMUnavailable
from ..services import Services
from ..vision import FigureAnalyzer
from .common import GROUNDING_RULES, as_json, first_sentences, truncate, valid_ids

log = logging.getLogger(__name__)
AGENT = "literature_reviewer"


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())[:80]


class LiteratureReviewer:
    def __init__(self, svc: Services, run_id: str) -> None:
        self.svc = svc
        self.run_id = run_id
        self.llm = svc.llm(run_id)
        self.run_dir = svc.settings.run_dir(run_id)

    # ---------------------------------------------------------------- search
    def search(self, topic: str, params: dict) -> tuple[list[dict], list[str]]:
        sources = params.get("sources", ["arxiv", "pubmed"])
        n = int(params.get("max_papers", 10))
        per = max(1, n // max(1, len(sources))) if len(sources) > 1 else n
        papers: list[Paper] = []
        errors: list[str] = []
        if "arxiv" in sources:
            try:
                papers += self.svc.arxiv.search(topic, max_results=per)
            except Exception as e:
                errors.append(f"arXiv unavailable: {e}")
                log.error("arXiv search failed: %s", e)
        if "pubmed" in sources:
            try:
                papers += self.svc.pubmed.search(topic, max_results=n - len(papers) if "arxiv" in sources else n)
            except Exception as e:
                errors.append(f"PubMed unavailable: {e}")
                log.error("PubMed search failed: %s", e)

        seen, keys, out = set(), set(), []
        for p in papers:
            nt = _norm_title(p.title)
            if not nt or nt in seen or not p.abstract:
                continue
            seen.add(nt)
            p.cite_key = make_cite_key(p, keys)
            d = p.to_dict()
            self.svc.db.save_paper(self.run_id, d)
            out.append(d)
        return out, errors

    # ------------------------------------------------------------------ PDFs
    def process_pdfs(self, papers: list[dict], params: dict) -> tuple[list[dict], list[str]]:
        if not params.get("download_pdfs", True):
            return papers, []
        max_pdfs = int(params.get("max_pdfs", 5))
        max_figs_total = int(params.get("max_figures", 12)) if params.get("analyze_figures", True) else 0
        figs_per_paper = int(params.get("max_figures_per_paper", 4))
        pdf_dir, fig_dir, txt_dir = self.run_dir / "pdfs", self.run_dir / "figures", self.run_dir / "text"
        txt_dir.mkdir(parents=True, exist_ok=True)
        errors: list[str] = []
        analyzer = FigureAnalyzer(self.llm) if self.llm.available else None
        candidates = [p for p in papers if p.get("pdf_url")][:max_pdfs]
        all_figs: list[tuple[dict, dict]] = []

        for p in candidates:
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", p["paper_id"])
            try:
                path = download_pdf(p["pdf_url"], pdf_dir / f"{safe}.pdf")
                doc = extract_document(path, fig_dir if max_figs_total else None, max_figures=figs_per_paper)
            except Exception as e:
                errors.append(f"{p['paper_id']}: PDF unavailable ({str(e)[:120]})")
                log.warning("PDF processing failed for %s: %s", p["paper_id"], e)
                continue
            p["pdf_path"] = str(path)
            p["n_pages"] = doc.n_pages
            (txt_dir / f"{safe}.json").write_text(json.dumps({"sections": doc.sections, "pages": doc.pages}),
                                                  encoding="utf-8")
            p["text_path"] = str(txt_dir / f"{safe}.json")
            for f in doc.figures:
                all_figs.append((p, {"id": f.id, "paper_id": p["paper_id"], "page": f.page, "kind": f.kind,
                                     "caption": f.caption, "image_path": f.image_path, "table_md": f.table_md,
                                     "source": "literature"}))
            self.svc.db.save_paper(self.run_id, p)

        # Prefer captioned figures, then cap the total sent to the vision model
        all_figs.sort(key=lambda pf: (not pf[1]["caption"], pf[1]["paper_id"], pf[1]["page"]))
        to_analyze = all_figs[:max_figs_total]

        def _analyze(pf):
            paper, fig = pf
            if analyzer and fig["image_path"]:
                fig["analysis"] = analyzer.analyze(fig["image_path"], kind=fig["kind"], page=fig["page"],
                                                   caption=fig["caption"], title=paper["title"])
            else:
                fig["analysis"] = {"error": "vision model unavailable"} if not analyzer else {}
            return fig

        with ThreadPoolExecutor(max_workers=self.svc.settings.llm_max_concurrency) as ex:
            analyzed = list(ex.map(_analyze, to_analyze))
        for fig in analyzed:
            self.svc.db.save_figure(self.run_id, fig)
        if not analyzer and to_analyze:
            errors.append("Vision model unavailable: figures extracted but not interpreted")
        return papers, errors

    # ------------------------------------------------------------------- RAG
    def index(self, papers: list[dict]) -> int:
        ids, texts, metas = [], [], []
        for p in papers:
            base = {"run_id": self.run_id, "paper_id": p["paper_id"], "title": p["title"][:200], "year": p.get("year") or 0}
            ids.append(f"{self.run_id}|{p['paper_id']}|abstract")
            texts.append(f"{p['title']}. {p['abstract']}")
            metas.append({**base, "kind": "abstract", "section": "abstract", "page": 0})
            tp = p.get("text_path")
            if tp and Path(tp).exists():
                data = json.loads(Path(tp).read_text(encoding="utf-8"))
                for pno, page_text in enumerate(data.get("pages", []), start=1):
                    for ci, chunk in enumerate(chunk_text(page_text)):
                        ids.append(f"{self.run_id}|{p['paper_id']}|p{pno}c{ci}")
                        texts.append(chunk)
                        metas.append({**base, "kind": "chunk", "section": "body", "page": pno})
        for f in self.svc.db.get_figures(self.run_id):
            a = f.get("analysis") or {}
            desc = " ".join(str(a.get(k, "")) for k in ("description", "interpretation")).strip()
            text = f"{f['kind'].title()} (page {f['page']}): {f.get('caption') or ''} {desc} {f.get('table_md') or ''}".strip()
            if len(text) > 30:
                ids.append(f"{self.run_id}|fig|{f['id']}")
                texts.append(text[:3000])
                metas.append({"run_id": self.run_id, "paper_id": f["paper_id"], "kind": "figure",
                              "section": f["kind"], "page": f["page"], "figure_id": f["id"]})
        return self.svc.store.add(ids, texts, metas)

    # -------------------------------------------------------------- analysis
    def _paper_context(self, p: dict) -> str:
        parts = [f"Abstract: {p['abstract']}"]
        tp = p.get("text_path")
        if tp and Path(tp).exists():
            secs = json.loads(Path(tp).read_text(encoding="utf-8")).get("sections", {})
            for name in ("methods", "experiments", "results", "discussion", "limitations", "conclusions"):
                if secs.get(name):
                    parts.append(f"{name.upper()}: {truncate(secs[name], 2500)}")
        figs = [f for f in self.svc.db.get_figures(self.run_id) if f["paper_id"] == p["paper_id"]]
        for f in figs:
            a = f.get("analysis") or {}
            if a.get("interpretation"):
                parts.append(f"FIGURE (page {f['page']}): {truncate(f.get('caption'), 200)} -> {a['interpretation']}")
        return "\n".join(parts)

    def analyze_paper(self, p: dict) -> dict:
        prompt = f"""Analyse this paper for a literature review.
Title: {p['title']} ({p.get('year')}) [{p['paper_id']}]
{truncate(self._paper_context(p), 14000)}

{GROUNDING_RULES}
Return JSON with keys:
"summary" (3-4 sentences), "methodology", "results" (include reported numbers only if present above),
"conclusions", "limitations" (list of strings), "key_contributions" (list), "datasets" (list), "metrics" (list),
"evidence_level" ("full text" if section text was provided, else "abstract only")."""
        try:
            res = self.llm.generate_json(prompt, agent=AGENT)
            if not isinstance(res, dict):
                raise LLMError("analysis not an object")
            res["evidence_level"] = "full text" if p.get("text_path") else "abstract only"
            return res
        except LLMUnavailable:
            raise
        except LLMError as e:
            log.warning("paper analysis failed for %s: %s", p["paper_id"], e)
            return {"summary": first_sentences(p["abstract"]), "error": str(e)[:200],
                    "evidence_level": "extractive fallback"}

    def analyze(self, topic: str, papers: list[dict]) -> tuple[list[dict], str, list[dict], list[str]]:
        errors: list[str] = []
        if not self.llm.available:
            for p in papers:
                p["analysis"] = {"summary": first_sentences(p["abstract"]), "evidence_level": "extractive fallback",
                                 "error": "LLM unavailable"}
                self.svc.db.save_paper(self.run_id, p)
            return papers, "", [], ["LLM unavailable: extractive summaries only; research gaps not identified"]

        with ThreadPoolExecutor(max_workers=self.svc.settings.llm_max_concurrency) as ex:
            analyses = list(ex.map(self.analyze_paper, papers))
        for p, a in zip(papers, analyses):
            p["analysis"] = a
            self.svc.db.save_paper(self.run_id, p)

        # Retrieve evidence about limitations / open problems across the corpus
        evidence = []
        for q in (f"limitations of current approaches to {topic}", f"future work open problems {topic}",
                  f"{topic} results compared to baseline"):
            for h in self.svc.store.query(q, k=5, run_id=self.run_id):
                evidence.append({"paper_id": h["metadata"]["paper_id"], "page": h["metadata"].get("page"),
                                 "kind": h["metadata"].get("kind"), "text": truncate(h["text"], 500)})
        uniq = {(e["paper_id"], e["text"][:80]): e for e in evidence}
        allowed = {p["paper_id"] for p in papers}
        corpus = [{"paper_id": p["paper_id"], "title": p["title"], "year": p.get("year"),
                   "summary": p["analysis"].get("summary"), "limitations": p["analysis"].get("limitations")}
                  for p in papers]
        prompt = f"""Research topic: {topic}

Paper analyses:
{as_json(corpus)}

Retrieved evidence passages:
{as_json(list(uniq.values())[:15])}

{GROUNDING_RULES}
Task: write a synthesis of the state of the art and identify 3-6 concrete research gaps.
Return JSON: {{"literature_summary": "2-3 paragraphs citing paper_ids in square brackets",
 "gaps": [{{"id": "G1", "title": "...", "description": "...", "type": "methodological|empirical|theoretical|data",
            "evidence": [{{"paper_id": "...", "finding": "what in that paper reveals the gap"}}]}}]}}"""
        try:
            res = self.llm.generate_json(prompt, agent=AGENT)
        except LLMError as e:
            return papers, "", [], [f"gap analysis failed: {e}"]
        gaps = []
        for i, g in enumerate(res.get("gaps") or [], start=1):
            ev = [e for e in (g.get("evidence") or []) if isinstance(e, dict) and e.get("paper_id") in allowed]
            if not ev:
                errors.append(f"dropped ungrounded gap '{g.get('title')}' (no valid citations)")
                continue
            gaps.append({"id": f"G{i}", "title": g.get("title", ""), "description": g.get("description", ""),
                         "type": g.get("type", ""), "evidence": ev})
        summary = res.get("literature_summary", "")
        # strip citations of unknown ids from the summary
        summary = re.sub(r"\[([^\]]+)\]", lambda m: m.group(0) if all(
            x.strip() in allowed for x in m.group(1).split(",")) else "", summary)
        return papers, summary, gaps, errors

    # convenience for the API
    @staticmethod
    def valid_paper_ids(papers: list[dict]) -> set[str]:
        return {p["paper_id"] for p in papers}


__all__ = ["LiteratureReviewer", "valid_ids"]
