import pymupdf as fitz

from scidiscovery.reports import latex_escape, render_html, render_latex, write_report
from scidiscovery.reports.latex import prose_to_latex


def _report(tmp_path):
    img = tmp_path / "fig.png"
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 50, 30), False)
    pix.clear_with(120)
    pix.save(img)
    return {
        "run_id": "r1", "title": "Effects of X on Y_z & 100%", "date": "2026-01-01",
        "abstract": "We test [@doe2024a] and [@unknownkey].",
        "sections": [{"heading": "Results", "body": "Para one $5.\n\nPara two [@doe2024a, @roe2023b].",
                      "tables": [{"caption": "Res", "columns": ["a", "b"], "rows": [[0.123456, "x_y"]]}],
                      "figures": [{"path": str(img), "file": "fig.png", "caption": "A figure [@roe2023b]."}]}],
        "references": [{"key": "doe2024a", "authors": ["Jane Doe"], "title": "T1", "venue": "V", "year": 2024,
                        "url": "https://x.org"},
                       {"key": "roe2023b", "authors": ["John Roe"], "title": "T2", "venue": "V", "year": 2023}],
    }


def test_latex_escape_blocks_injection():
    s = latex_escape(r"\input{/etc/passwd} 50% & $x$ #1 a_b ~ ^")
    assert r"\input" not in s
    assert r"\textbackslash{}input\{" in s
    assert r"50\%" in s and r"\&" in s and r"\$x\$" in s and r"a\_b" in s


def test_citations_only_valid_keys():
    out = prose_to_latex("See [@a, @b] and [@zzz].", {"a", "b"})
    assert r"\cite{a,b}" in out and "zzz" not in out


def test_render_latex_and_html(tmp_path):
    rep = _report(tmp_path)
    tex = render_latex(rep)
    assert r"\begin{document}" in tex and r"\bibitem{doe2024a}" in tex
    assert r"\cite{doe2024a}" in tex and "unknownkey" not in tex
    assert r"Y\_z \& 100\%" in tex
    html = render_html(rep)
    assert "[1]" in html and "unknownkey" not in html


def test_write_report_fallback_pdf(tmp_path):
    rep = _report(tmp_path)
    info = write_report(rep, tmp_path / "out", latex_engine="definitely-not-installed")
    assert (tmp_path / "out" / "report.tex").exists()
    assert (tmp_path / "out" / "report.html").exists()
    if not info["latex_compiled"]:
        assert info["pdf_renderer"] == "pymupdf-fallback"
    pdf = fitz.open(info["pdf_path"])
    assert pdf.page_count >= 1
    assert "Results" in "".join(p.get_text() for p in pdf)
