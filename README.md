# SciDiscovery — Autonomous Multimodal Scientific Discovery Agent

SciDiscovery takes a research topic and autonomously **discovers literature
(arXiv + PubMed), extracts full-text PDFs and figures, builds a persistent RAG
index, identifies research gaps, generates and ranks testable hypotheses, asks
you to approve them, designs and runs Python experiments in an isolated Docker
sandbox, debugs failures automatically, evaluates results statistically against
a baseline, and writes a LaTeX/PDF research paper** — with live monitoring in a
Streamlit dashboard.

Five agents are orchestrated by LangGraph with SQLite checkpointing:

| Agent | What it does |
|---|---|
| **Literature Reviewer** | arXiv/PubMed retrieval, PDF download + text/section/figure/table extraction (PyMuPDF), Gemini-vision figure interpretation, ChromaDB indexing, per-paper analysis, evidence-grounded gap identification |
| **Hypothesis Generator** | Falsifiable hypotheses with H0, variables, methodology, proxy limitations; ranked by feasibility, evidence and novelty (LLM + embedding-distance novelty) |
| **Code Executor** | Experiment design → code generation under a strict result contract → AST safety check → Docker execution → LLM auto-debug (bounded retries) → reward vs. baseline |
| **Critic** | Paired t-test / Wilcoxon, bootstrap & t confidence intervals, effect sizes, data-leakage heuristics, LLM methodology review; requests revisions |
| **Synthesis** | Full paper (abstract → conclusion, tables, figures, references) as LaTeX + PDF + HTML, with citation validation and number-fabrication checks |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design,
[docs/EVALUATION.md](docs/EVALUATION.md) for test/evaluation results and
[docs/SAMPLE_RUN.md](docs/SAMPLE_RUN.md) for a real end-to-end run.

**Status:** 50 offline tests pass; arXiv, PubMed, Gemini text and Gemini vision
were verified live; a real end-to-end run produced a compiled LaTeX/PDF paper.
Docker was not available on the development machine, so sandboxed experiment
*execution* is unit-tested but not yet verified end to end (see
[Limitations](docs/EVALUATION.md#4-limitations-and-remaining-configuration)).

| Research Workspace | Hypothesis Explorer |
|---|---|
| ![workspace](docs/screenshots/1_research_workspace.png) | ![hypotheses](docs/screenshots/3_hypothesis_explorer.png) |
| **Multimodal Explorer** | **Agent Monitor** |
| ![figures](docs/screenshots/6_multimodal_explorer.png) | ![agents](docs/screenshots/5_agent_monitor.png) |

More: [Literature](docs/screenshots/2_literature_explorer.png) ·
[Experiments](docs/screenshots/4_experiment_monitor.png) ·
[Reports](docs/screenshots/7_research_reports.png)

---

## 1. Installation

Requirements: Python 3.10+ (tested on 3.11), Git. Optional: Docker (required to
*execute* experiments), a LaTeX engine (Tectonic is auto-installable).

```bash
git clone <your-repo-url> scidiscovery && cd scidiscovery
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU torch keeps the install small
pip install -r requirements.txt
```

> **Windows note:** if your project path is long and Windows long-path support
> is disabled, pip may fail with `WinError 3`. Create the venv at a short path
> (e.g. `python -m venv %LOCALAPPDATA%\sdvenv`) or enable long paths.

### LaTeX (PDF reports)
```bash
python scripts/install_tectonic.py     # downloads the Tectonic binary to ./bin (auto-detected)
```
TeX Live / MiKTeX `pdflatex` on PATH also works. Without any engine the app
still writes `report.tex` and renders the PDF with PyMuPDF.

### Docker sandbox (experiment execution)
Install Docker Desktop / Docker Engine, then build the sandbox image:
```bash
python -m scidiscovery.cli build-sandbox      # = docker build -t scidiscovery-sandbox:latest sandbox/
```
Without Docker, the pipeline still runs end to end, but generated code is
**not executed** — experiments are recorded as `sandbox_unavailable` and the
report says so explicitly. Generated code is never run on the host.

## 2. Configuration

```bash
cp .env.example .env     # then edit .env
```

| Variable | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | yes (for LLM stages) | Google AI Studio key — https://aistudio.google.com/apikey |
| `GEMINI_MODEL`, `GEMINI_VISION_MODEL` | no | default `gemini-3.6-flash`; `GEMINI_FALLBACK_MODELS` are tried when it is overloaded |
| `GEMINI_PRICE_INPUT_PER_M`, `GEMINI_PRICE_OUTPUT_PER_M` | no | USD/1M tokens for the cost monitor |
| `NCBI_API_KEY`, `NCBI_EMAIL` | no | higher PubMed rate limits |
| `SCIDISCOVERY_DATA_DIR` | no | default `./data` (SQLite, ChromaDB, PDFs, reports) |
| `EMBEDDING_MODEL` | no | default `sentence-transformers/all-MiniLM-L6-v2` |
| `SANDBOX_IMAGE`, `SANDBOX_TIMEOUT_S`, `SANDBOX_MEMORY`, `SANDBOX_CPUS`, `SANDBOX_PIDS_LIMIT` | no | sandbox limits |
| `LATEX_ENGINE` | no | explicit engine path; auto-detects `bin/tectonic`, `tectonic`, `pdflatex` |
| `API_HOST`, `API_PORT`, `SCIDISCOVERY_API_URL` | no | backend address (dashboard uses `SCIDISCOVERY_API_URL`) |

Check what is available:
```bash
python -m scidiscovery.cli health
```

## 3. Running

**Backend** (terminal 1):
```bash
python -m scidiscovery.api.main          # http://127.0.0.1:8000  (OpenAPI docs at /docs)
```
**Dashboard** (terminal 2):
```bash
streamlit run dashboard/app.py           # http://localhost:8501
```

Dashboard sections:
1. **Research Workspace** — enter a topic, configure sources/limits/retries, start runs, live pipeline progress, history.
2. **Literature Explorer** — papers, abstracts, structured summaries, BibTeX citations, gaps, semantic RAG search.
3. **Hypothesis Explorer** — ranked table, score chart, side-by-side comparison, **approve** to resume the run.
4. **Experiment Monitor** — generated code, stdout/stderr, results JSON, reward per attempt, statistics, critic verdicts, figures.
5. **Agent Monitor** — per-agent time, LLM calls, tokens and estimated cost, full workflow timeline, LangGraph Mermaid graph.
6. **Multimodal Explorer** — extracted figures/tables with page numbers, captions and vision-model interpretations.
7. **Research Reports** — integrity summary, HTML preview, PDF / LaTeX / HTML downloads.

**Headless CLI:**
```bash
python -m scidiscovery.cli run "calibration of classifiers for clinical risk prediction"   # pauses for approval
python -m scidiscovery.cli approve <RUN_ID> H1
python -m scidiscovery.cli run "..." --auto-approve --max-papers 8
python scripts/sample_run.py                 # full demo run, writes docs/SAMPLE_RUN.md
```

Dashboard deep links: `http://localhost:8501/?section=agent-monitor&run=<RUN_ID>`.
`python scripts/capture_screenshots.py <RUN_ID>` regenerates `docs/screenshots`
(needs `pip install playwright` and a local Edge/Chrome).

## 4. Tests

```bash
pytest                 # unit + integration (offline, deterministic)
pytest -m live         # real arXiv, PubMed, Gemini and Docker (skips what is not configured)
```

## 5. Project layout

```
scidiscovery/
  config.py  services.py  cli.py  logging_setup.py
  llm/         base.py (interface, JSON parsing)  gemini.py (google-genai, usage/cost)
  literature/  arxiv_client.py  pubmed_client.py  pdf.py (download/extract/figures/tables/chunking)  models.py
  rag/         store.py (Sentence-Transformers + ChromaDB)
  vision/      figure_analyzer.py (VLM figure interpretation)
  sandbox/     code_safety.py (AST pre-check)  docker_executor.py (isolated execution)
  stats/       evaluation.py (tests, CIs, effect sizes, leakage, reward)
  agents/      literature.py  hypothesis.py  executor.py  critic.py  synthesis.py
  graph/       state.py  workflow.py (LangGraph, checkpoints, approval interrupt)
  reports/     latex.py (LaTeX/HTML render, tectonic/pdflatex, PyMuPDF fallback)
  api/         main.py (FastAPI)
dashboard/app.py         Streamlit UI
sandbox/Dockerfile       experiment runtime image
scripts/                 install_tectonic.py, sample_run.py
tests/                   pytest suite (fakes in conftest.py)
docs/                    ARCHITECTURE.md, EVALUATION.md, SAMPLE_RUN.md, screenshots/
```

## 6. Design principles

* **No fabricated findings.** Results tables come from SciPy, not the LLM.
  Citations are restricted to retrieved papers (unknown ones are removed and
  counted); decimals in the prose that don't appear in the computed facts are
  flagged in the report's integrity block; hypotheses and gaps without valid
  supporting papers are discarded.
* **Graceful degradation.** Missing LLM → extractive summaries and a
  template report; missing Docker → code generated but not executed; missing
  LaTeX → PyMuPDF PDF; arXiv/PubMed outages → recorded and the other source used.
* **Never execute untrusted code on the host.**

## 7. Known limitations

See the "Limitations" section of [docs/EVALUATION.md](docs/EVALUATION.md).

## License
MIT
