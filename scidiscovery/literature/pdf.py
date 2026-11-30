"""PDF download, text extraction, section splitting and figure/table extraction (PyMuPDF)."""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from .http import RateLimitedSession

log = logging.getLogger(__name__)

MAX_PDF_BYTES = 40 * 1024 * 1024
# a caption needs a separator after the number ("Figure 2:", "Fig. 3.", "Table 1 |"), not "Figure 1 shows ..."
CAPTION_RE = re.compile(r"^\s*(fig(?:ure)?\.?|table)\s*(\d+|[IVX]+)(?:[-.]\d+)?\s*[:.|\-–—]", re.I)
SECTION_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+|[IVX]+\.\s+)?"
    r"(abstract|introduction|background|related work|methods?|methodology|materials and methods|approach|"
    r"experiments?|experimental setup|results?|results and discussion|discussion|limitations|conclusions?|"
    r"references|bibliography|acknowledg(?:e)?ments?)\s*$",
    re.I,
)


TOC_RE = re.compile(r"(\.\s?){6,}|…{3,}|Error! Bookmark|Bookmark not defined", re.I)


def is_toc_entry(text: str) -> bool:
    """True for List-of-Figures style lines ('Figure 2. Title ........ 12')."""
    return bool(TOC_RE.search(text or ""))


@dataclass
class ExtractedFigure:
    id: str
    page: int
    kind: str  # figure | table
    caption: str
    image_path: str = ""
    table_md: str = ""


@dataclass
class ExtractedDocument:
    n_pages: int
    pages: list[str]
    sections: dict[str, str]
    figures: list[ExtractedFigure] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(self.pages)


def download_pdf(url: str, dest: Path, http: RateLimitedSession | None = None) -> Path:
    """Download a PDF, validating the magic bytes and size. Returns the local path."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    http = http or RateLimitedSession(min_interval_s=1.0, timeout=60)
    r = http.get(url, stream=True, allow_redirects=True)
    data = bytearray()
    for chunk in r.iter_content(65536):
        data.extend(chunk)
        if len(data) > MAX_PDF_BYTES:
            raise ValueError(f"PDF exceeds {MAX_PDF_BYTES // 1024 // 1024} MB limit")
    if not bytes(data[:1024]).lstrip().startswith(b"%PDF"):
        raise ValueError("Downloaded content is not a PDF")
    dest.write_bytes(bytes(data))
    return dest


def _split_sections(pages: list[str]) -> dict[str, str]:
    sections: dict[str, list[str]] = {"preamble": []}
    current = "preamble"
    for page in pages:
        for line in page.splitlines():
            m = SECTION_RE.match(line.strip())
            if m and len(line.strip()) < 60:
                name = m.group(1).lower()
                name = {"method": "methods", "methodology": "methods", "materials and methods": "methods",
                        "approach": "methods", "result": "results", "conclusion": "conclusions",
                        "experiment": "experiments", "bibliography": "references"}.get(name, name)
                current = name
                sections.setdefault(current, [])
                continue
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}


def _table_to_md(table) -> str:
    try:
        rows = table.extract()
    except Exception:
        return ""
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if r]
    if len(rows) < 2:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    md += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(md)


def extract_document(
    pdf_path: Path,
    figure_dir: Path | None = None,
    max_pages: int = 30,
    max_figures: int = 12,
    min_image_px: int = 120,
) -> ExtractedDocument:
    """Extract page text, sections, figures (raster + vector regions) and tables."""
    doc = fitz.open(pdf_path)
    try:
        n_pages = doc.page_count
        pages: list[str] = []
        figures: list[ExtractedFigure] = []
        stem = hashlib.md5(str(pdf_path).encode()).hexdigest()[:8]
        if figure_dir:
            figure_dir.mkdir(parents=True, exist_ok=True)

        for pno in range(min(n_pages, max_pages)):
            page = doc[pno]
            pages.append(page.get_text("text"))
            if not figure_dir or len(figures) >= max_figures:
                continue

            blocks = [b for b in page.get_text("blocks") if b[6] == 0]  # text blocks
            captions = [(fitz.Rect(b[:4]), " ".join(b[4].split())) for b in blocks
                        if CAPTION_RE.match(b[4]) and not is_toc_entry(b[4])]
            if sum(1 for b in blocks if is_toc_entry(b[4])) >= 3:
                captions = []  # a "List of Figures/Tables" page, not real figures
            img_rects = []
            for info in page.get_image_info(xrefs=True):
                r = fitz.Rect(info["bbox"])
                if r.width >= min_image_px * 0.5 and r.height >= min_image_px * 0.5:
                    img_rects.append(r)

            used_imgs: set[int] = set()
            for cap_rect, cap_text in captions:
                if len(figures) >= max_figures:
                    break
                kind = "table" if cap_text.lower().startswith("table") else "figure"
                fid = f"{stem}-p{pno + 1}-{len(figures) + 1}"
                fig = ExtractedFigure(id=fid, page=pno + 1, kind=kind, caption=cap_text[:800])

                if kind == "figure":
                    # nearest image above the caption, else render the region above it (vector figure)
                    best, best_d = None, 1e9
                    for i, r in enumerate(img_rects):
                        if i in used_imgs:
                            continue
                        d = cap_rect.y0 - r.y1
                        if -20 <= d < best_d and d < 250:
                            best, best_d = i, d
                    if best is not None:
                        used_imgs.add(best)
                        clip = img_rects[best]
                    else:
                        top = max(page.rect.y0 + 36, cap_rect.y0 - page.rect.height * 0.45)
                        clip = fitz.Rect(page.rect.x0 + 30, top, page.rect.x1 - 30, cap_rect.y0)
                    if clip.height < 40 or clip.width < 60:
                        continue
                    pix = page.get_pixmap(clip=clip, dpi=150)
                    path = figure_dir / f"{fid}.png"
                    pix.save(path)
                    fig.image_path = str(path)
                else:
                    try:
                        tabs = page.find_tables()
                        cands = [t for t in tabs.tables if fitz.Rect(t.bbox).y0 >= cap_rect.y0 - 10]
                        if cands:
                            t = min(cands, key=lambda t: fitz.Rect(t.bbox).y0)
                            fig.table_md = _table_to_md(t)
                            clip = fitz.Rect(t.bbox)
                        else:
                            clip = fitz.Rect(page.rect.x0 + 30, cap_rect.y0,
                                             page.rect.x1 - 30, min(page.rect.y1 - 36, cap_rect.y1 + page.rect.height * 0.35))
                        pix = page.get_pixmap(clip=clip, dpi=150)
                        path = figure_dir / f"{fid}.png"
                        pix.save(path)
                        fig.image_path = str(path)
                    except Exception as e:
                        log.debug("table extraction failed p%d: %s", pno + 1, e)
                figures.append(fig)

            # Large uncaptioned raster images (charts without detectable captions)
            for i, r in enumerate(img_rects):
                if i in used_imgs or len(figures) >= max_figures:
                    continue
                if r.width >= min_image_px * 1.5 and r.height >= min_image_px:
                    fid = f"{stem}-p{pno + 1}-{len(figures) + 1}"
                    path = figure_dir / f"{fid}.png"
                    page.get_pixmap(clip=r, dpi=150).save(path)
                    figures.append(ExtractedFigure(id=fid, page=pno + 1, kind="figure", caption="", image_path=str(path)))

        return ExtractedDocument(n_pages=n_pages, pages=pages, sections=_split_sections(pages), figures=figures)
    finally:
        doc.close()


def chunk_text(text: str, chunk_chars: int = 1200, overlap: int = 200) -> list[str]:
    """Paragraph-aware chunking with character overlap."""
    text = re.sub(r"[ \t]+", " ", text)
    paras = [p.strip() for p in re.split(r"\n\s*\n|(?<=\.)\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 1 <= chunk_chars:
            cur = f"{cur} {p}".strip()
            continue
        if cur:
            chunks.append(cur)
        while len(p) > chunk_chars:
            chunks.append(p[:chunk_chars])
            p = p[chunk_chars - overlap :]
        cur = (chunks[-1][-overlap:] + " " + p).strip() if chunks and overlap else p
    if cur:
        chunks.append(cur)
    return [c for c in chunks if len(c) > 80]
