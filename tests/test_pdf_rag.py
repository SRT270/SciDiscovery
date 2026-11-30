import pymupdf as fitz

from scidiscovery.literature.pdf import chunk_text, extract_document
from scidiscovery.rag import VectorStore

from .conftest import embed_fn


def _make_pdf(path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "1 Introduction", fontsize=12)
    page.insert_text((72, 90), "Calibration matters for medical models.", fontsize=10)
    page.insert_text((72, 130), "2 Methods", fontsize=12)
    page.insert_text((72, 148), "We use cross validation with gradient boosting.", fontsize=10)
    # a raster "chart"
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 300, 200), False)
    pix.clear_with(200)
    page.insert_image(fitz.Rect(72, 200, 372, 400), pixmap=pix)
    page.insert_text((72, 420), "Figure 1: Reliability diagram of the proposed method.", fontsize=9)
    page.insert_text((72, 470), "3 Results", fontsize=12)
    page.insert_text((72, 488), "Our method reduces ECE by half.", fontsize=10)
    doc.save(path)
    doc.close()


def test_extract_document_with_figure(tmp_path):
    pdf = tmp_path / "p.pdf"
    _make_pdf(pdf)
    doc = extract_document(pdf, tmp_path / "figs")
    assert doc.n_pages == 1
    assert "methods" in doc.sections and "results" in doc.sections
    assert "gradient boosting" in doc.sections["methods"]
    figs = [f for f in doc.figures if f.kind == "figure"]
    assert figs, "figure not extracted"
    f = figs[0]
    assert f.page == 1 and f.caption.startswith("Figure 1")
    assert (tmp_path / "figs").joinpath(f.image_path.split("\\")[-1].split("/")[-1]).exists()


def test_list_of_figures_page_is_not_extracted(tmp_path):
    from scidiscovery.literature.pdf import is_toc_entry
    assert is_toc_entry("Figure 4-2. SHAP Values for Phase 1. ...................... 12")
    assert is_toc_entry("Figure 2-1. Model. Error! Bookmark not defined.")
    assert not is_toc_entry("Figure 1: Reliability diagram of the proposed method.")
    from scidiscovery.literature.pdf import CAPTION_RE
    assert CAPTION_RE.match("Figure 1: Reliability diagram")
    assert CAPTION_RE.match("Fig. 3. Results") and CAPTION_RE.match("Table 2-1. Data") and CAPTION_RE.match("TABLE IV | x")
    assert not CAPTION_RE.match("Figure 1 shows an example of the rule creation")
    doc = fitz.open()
    page = doc.new_page()
    for i in range(4):
        page.insert_text((72, 72 + 30 * i), f"Figure {i + 1}. Some title . . . . . . . . . . . . {i + 3}", fontsize=10)
    pdf = tmp_path / "toc.pdf"
    doc.save(pdf)
    assert extract_document(pdf, tmp_path / "f").figures == []


def test_chunking_overlap():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(10))
    chunks = chunk_text(text, chunk_chars=500, overlap=100)
    assert len(chunks) > 3
    assert all(len(c) <= 700 for c in chunks)


def test_vector_store_scoped_queries(tmp_path):
    vs = VectorStore(tmp_path / "chroma", embed_fn=embed_fn)
    vs.add(["a", "b", "c"], ["calibration of neural networks", "protein folding with transformers",
                            "calibration reliability diagram figure"],
           [{"run_id": "r1", "paper_id": "p1", "kind": "abstract"}, {"run_id": "r1", "paper_id": "p2", "kind": "chunk"},
            {"run_id": "r2", "paper_id": "p3", "kind": "figure"}])
    hits = vs.query("calibration", k=5, run_id="r1")
    assert hits[0]["metadata"]["paper_id"] == "p1"
    assert all(h["metadata"]["run_id"] == "r1" for h in hits)
    assert vs.query("calibration", k=5, run_id="r2", kind="figure")[0]["id"] == "c"
    assert vs.count("r1") == 2
    sims = vs.similarity("calibration networks", ["calibration of neural networks", "protein folding"])
    assert sims[0] > sims[1]
    vs.delete_run("r1")
    assert vs.count("r1") == 0
    # persistence: reopen
    vs2 = VectorStore(tmp_path / "chroma", embed_fn=embed_fn)
    assert vs2.count("r2") == 1
