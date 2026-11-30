"""Render a structured report to LaTeX and HTML, and compile a PDF.

The report is a plain dict (see agents/synthesis.py). Prose may contain
citation markers ``[@cite_key]`` which become ``\\cite{cite_key}`` in LaTeX.
All other text is escaped, so model output can never inject LaTeX commands.

PDF: tectonic / pdflatex if available; otherwise a PyMuPDF (fitz.Story)
rendering of the HTML version, so a PDF is always produced.
"""
from __future__ import annotations

import html
import logging
import re
import shutil
import subprocess
from pathlib import Path

from ..config import PROJECT_ROOT

log = logging.getLogger(__name__)

CITE_RE = re.compile(r"\[@([A-Za-z0-9_:.\-]+(?:\s*[,;]\s*@?[A-Za-z0-9_:.\-]+)*)\]")
_LATEX_SPECIAL = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "<": r"\textless{}", ">": r"\textgreater{}",
}
_UNICODE = {"≤": r"$\leq$", "≥": r"$\geq$", "±": r"$\pm$", "×": r"$\times$", "→": r"$\rightarrow$",
            "α": r"$\alpha$", "β": r"$\beta$", "μ": r"$\mu$", "σ": r"$\sigma$", "–": "--", "—": "---",
            "“": "``", "”": "''", "’": "'", "‘": "`", "≈": r"$\approx$", "…": r"\ldots{}"}


def latex_escape(text: str) -> str:
    out = "".join(_LATEX_SPECIAL.get(c, c) for c in str(text or ""))
    for k, v in _UNICODE.items():
        out = out.replace(k, v)
    # drop any remaining non-latin1 characters pdflatex cannot typeset
    return out.encode("latin-1", "ignore").decode("latin-1")


def _split_keys(group: str) -> list[str]:
    return [k.strip().lstrip("@") for k in re.split(r"[,;]", group) if k.strip()]


def prose_to_latex(text: str, valid_keys: set[str]) -> str:
    parts, last = [], 0
    for m in CITE_RE.finditer(text or ""):
        parts.append(latex_escape(text[last:m.start()]))
        keys = [k for k in _split_keys(m.group(1)) if k in valid_keys]
        if keys:
            parts.append(r"~\cite{" + ",".join(keys) + "}")
        last = m.end()
    parts.append(latex_escape((text or "")[last:]))
    paras = re.split(r"\n\s*\n", "".join(parts))
    return "\n\n".join(p.strip() for p in paras if p.strip())


def prose_to_html(text: str, key_numbers: dict[str, int]) -> str:
    parts, last = [], 0
    for m in CITE_RE.finditer(text or ""):
        parts.append(html.escape(text[last:m.start()]))
        nums = [str(key_numbers[k]) for k in _split_keys(m.group(1)) if k in key_numbers]
        if nums:
            parts.append(" [" + ", ".join(nums) + "]")
        last = m.end()
    parts.append(html.escape((text or "")[last:]))
    return "".join(f"<p>{p.strip()}</p>" for p in re.split(r"\n\s*\n", "".join(parts)) if p.strip())


def _fmt(v, nd: int = 4) -> str:
    if v is None:
        return "--"
    if isinstance(v, float):
        return f"{v:.{nd}g}" if abs(v) < 1e-3 and v != 0 else f"{v:.{nd}f}".rstrip("0").rstrip(".")
    return str(v)


def _bib_latex(ref: dict) -> str:
    authors = ref.get("authors") or []
    a = ", ".join(authors[:6]) + (" et al." if len(authors) > 6 else "")
    s = f"\\bibitem{{{ref['key']}}} {latex_escape(a)}. \\newblock {latex_escape(ref['title'])}. "
    s += f"\\newblock \\emph{{{latex_escape(ref.get('venue') or '')}}}, {ref.get('year') or 'n.d.'}."
    if ref.get("doi"):
        s += f" doi:{latex_escape(ref['doi'])}."
    if ref.get("url"):
        s += f" \\url{{{ref['url']}}}"
    return s


def render_latex(report: dict) -> str:
    keys = {r["key"] for r in report.get("references", [])}
    L = [r"\documentclass[11pt]{article}",
         r"\usepackage[margin=1in]{geometry}", r"\usepackage{graphicx}", r"\usepackage{booktabs}",
         r"\usepackage{url}", r"\usepackage{amsmath}", r"\usepackage[T1]{fontenc}", r"\usepackage{float}",
         r"\title{" + latex_escape(report["title"]) + "}",
         r"\author{SciDiscovery Autonomous Research Agent\\\small Run " + latex_escape(report.get("run_id", "")) + "}",
         r"\date{" + latex_escape(report.get("date", "")) + "}",
         r"\begin{document}", r"\maketitle",
         r"\begin{abstract}", prose_to_latex(report.get("abstract", ""), keys), r"\end{abstract}"]
    for sec in report.get("sections", []):
        L.append(r"\section{" + latex_escape(sec["heading"]) + "}")
        L.append(prose_to_latex(sec.get("body", ""), keys))
        for tbl in sec.get("tables", []):
            cols = tbl["columns"]
            L += [r"\begin{table}[H]", r"\centering", r"\small",
                  r"\caption{" + latex_escape(tbl["caption"]) + "}",
                  r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule",
                  " & ".join(latex_escape(c) for c in cols) + r" \\", r"\midrule"]
            for row in tbl["rows"]:
                L.append(" & ".join(latex_escape(_fmt(c)) for c in row) + r" \\")
            L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        for fig in sec.get("figures", []):
            L += [r"\begin{figure}[H]", r"\centering",
                  r"\includegraphics[width=0.8\linewidth,height=0.4\textheight,keepaspectratio]{" + fig["file"] + "}",
                  r"\caption{" + prose_to_latex(fig["caption"], keys) + "}", r"\end{figure}"]
    if report.get("references"):
        L.append(r"\begin{thebibliography}{99}")
        L += [_bib_latex(r) for r in report["references"]]
        L.append(r"\end{thebibliography}")
    L.append(r"\end{document}")
    return "\n".join(L)


def render_html(report: dict, for_pdf: bool = False) -> str:
    nums = {r["key"]: i for i, r in enumerate(report.get("references", []), start=1)}
    H = [f"<h1>{html.escape(report['title'])}</h1>",
         f"<p><i>SciDiscovery Autonomous Research Agent - run {html.escape(report.get('run_id', ''))} - "
         f"{html.escape(report.get('date', ''))}</i></p>",
         "<h2>Abstract</h2>", prose_to_html(report.get("abstract", ""), nums)]
    for i, sec in enumerate(report.get("sections", []), start=1):
        H.append(f"<h2>{i}. {html.escape(sec['heading'])}</h2>")
        H.append(prose_to_html(sec.get("body", ""), nums))
        for tbl in sec.get("tables", []):
            H.append(f"<p><b>{html.escape(tbl['caption'])}</b></p><table border='1' cellpadding='3'>")
            H.append("<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in tbl["columns"]) + "</tr>")
            for row in tbl["rows"]:
                H.append("<tr>" + "".join(f"<td>{html.escape(_fmt(c))}</td>" for c in row) + "</tr>")
            H.append("</table>")
        for fig in sec.get("figures", []):
            H.append(f"<p><img src='{html.escape(fig['file'])}' width='420'/></p>"
                     f"<p><i>{prose_to_html(fig['caption'], nums)}</i></p>")
    if report.get("references"):
        H.append("<h2>References</h2>")
        for r in report["references"]:
            a = ", ".join((r.get("authors") or [])[:6]) + (" et al." if len(r.get("authors") or []) > 6 else "")
            H.append(f"<p>[{nums[r['key']]}] {html.escape(a)}. {html.escape(r['title'])}. "
                     f"<i>{html.escape(r.get('venue') or '')}</i>, {r.get('year') or 'n.d.'}. "
                     f"{html.escape(r.get('url') or '')}</p>")
    body = "\n".join(H)
    if for_pdf:
        return body
    return ("<html><head><meta charset='utf-8'><style>body{font-family:Georgia,serif;max-width:860px;margin:auto;"
            "line-height:1.5} table{border-collapse:collapse} img{max-width:100%}</style></head><body>"
            + body + "</body></html>")


def find_latex_engine(configured: str = "") -> str | None:
    cands = [configured] if configured else []
    cands += [str(PROJECT_ROOT / "bin" / "tectonic.exe"), str(PROJECT_ROOT / "bin" / "tectonic"), "tectonic", "pdflatex"]
    for c in cands:
        if not c:
            continue
        p = shutil.which(c) or (c if Path(c).exists() else None)
        if p:
            return p
    return None


def compile_latex(tex_path: Path, engine: str | None, timeout: int = 300) -> tuple[bool, str]:
    if not engine:
        return False, "no LaTeX engine found (install tectonic via scripts/install_tectonic.py, or TeX Live/MiKTeX)"
    wd = tex_path.parent
    name = Path(engine).name.lower()
    try:
        if "tectonic" in name:
            r = subprocess.run([engine, tex_path.name], cwd=wd, capture_output=True, text=True, timeout=timeout)
            ok, log_text = r.returncode == 0, r.stdout + r.stderr
        else:
            log_text, ok = "", True
            for _ in range(2):
                r = subprocess.run([engine, "-interaction=nonstopmode", "-halt-on-error", tex_path.name], cwd=wd,
                                   capture_output=True, text=True, timeout=timeout)
                log_text += r.stdout[-3000:]
                ok = r.returncode == 0
                if not ok:
                    break
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    ok = ok and tex_path.with_suffix(".pdf").exists()
    return ok, log_text[-4000:]


def html_to_pdf(html_body: str, out_pdf: Path, asset_dir: Path) -> None:
    import pymupdf as fitz

    css = "body{font-family:serif;font-size:10pt;} h1{font-size:16pt;} h2{font-size:13pt;} td,th{font-size:8pt;}"
    story = fitz.Story(html=html_body, user_css=css, archive=str(asset_dir))
    writer = fitz.DocumentWriter(str(out_pdf))
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (54, 54, -54, -54)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()


def write_report(report: dict, out_dir: Path, latex_engine: str = "") -> dict:
    """Write report.tex, report.html, report.json and report.pdf. Returns file info."""
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    # copy figures next to the .tex so relative includes work
    for sec in report.get("sections", []):
        for fig in sec.get("figures", []):
            src = Path(fig["path"])
            dst = out_dir / fig["file"]
            if src.exists() and src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)
    tex = out_dir / "report.tex"
    tex.write_text(render_latex(report), encoding="utf-8")
    (out_dir / "report.html").write_text(render_html(report), encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")

    engine = find_latex_engine(latex_engine)
    ok, log_text = compile_latex(tex, engine)
    pdf = out_dir / "report.pdf"
    info = {"tex_path": str(tex), "html_path": str(out_dir / "report.html"), "pdf_path": str(pdf),
            "latex_engine": engine, "latex_compiled": ok, "latex_log": log_text[-2000:]}
    if not ok:
        log.warning("LaTeX compilation unavailable/failed; using PyMuPDF fallback renderer")
        try:
            html_to_pdf(render_html(report, for_pdf=True), pdf, out_dir)
            info["pdf_renderer"] = "pymupdf-fallback"
        except Exception as e:
            info["pdf_renderer"] = "none"
            info["pdf_error"] = str(e)
            info["pdf_path"] = ""
    else:
        info["pdf_renderer"] = Path(engine).stem
    return info
