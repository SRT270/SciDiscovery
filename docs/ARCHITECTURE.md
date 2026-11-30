# SciDiscovery Architecture

## 1. Overview

```
 Streamlit dashboard  ──HTTP──▶  FastAPI backend  ──▶  ResearchRunner (LangGraph, SQLite checkpoints)
 (dashboard/app.py)              (scidiscovery/api)        │
                                                           ├─ Literature Reviewer ─▶ arXiv API, PubMed E-utilities,
                                                           │                         PyMuPDF, Gemini vision, ChromaDB
                                                           ├─ Hypothesis Generator ─▶ Gemini, ChromaDB (evidence + novelty)
                                                           ├─ Code Executor ───────▶ Gemini, AST safety check, Docker sandbox
                                                           ├─ Critic ──────────────▶ SciPy statistics, leakage heuristics, Gemini
                                                           └─ Synthesis ───────────▶ Gemini, LaTeX (tectonic/pdflatex) | PyMuPDF PDF
 Persistent state: data/scidiscovery.db (research history) · data/checkpoints.db (LangGraph) ·
                   data/chroma (vectors) · data/runs/<run_id>/ (PDFs, figures, experiments, report)
```

All agents depend on a `Services` container (`scidiscovery/services.py`), never
on concrete clients, so every external dependency (LLM, embedder, sandbox,
literature APIs) can be replaced — which the test suite does with scripted fakes.

## 2. LangGraph workflow

```mermaid
flowchart TD
  S([START]) --> A[literature_search]
  A -->|papers| B[pdf_processing]
  A -->|none| X([END: failed])
  B --> C[rag_indexing] --> D[literature_analysis]
  D -->|LLM ok| E[hypothesis_generation]
  D -->|LLM unavailable| Z[synthesis]
  E -->|hypotheses| F{{hypothesis_approval<br/>interrupt()}}
  E -->|none| Z
  F -->|approved| G[experiment_design]
  F -->|none| Z
  G --> H[code_generation] --> I[sandbox_execution]
  I -->|error/timeout/rejected & retries left| J[auto_debug] --> I
  I -->|success / unavailable / retries exhausted| K[statistical_evaluation]
  K --> L[critic_review]
  L -->|revise & budget left| H
  L -->|next approved hypothesis| G
  L -->|done| Z
  Z --> T([END])
```

* **Shared state** – `graph/state.py` (`ResearchState`): papers, gaps,
  hypotheses, approval, the working memory of the hypothesis under test
  (`current`), final per-hypothesis `outcomes`, and an additive `errors` list.
* **Checkpointing** – `SqliteSaver` with `thread_id = run_id`. Every node
  transition is persisted; a run paused at `hypothesis_approval` survives API
  restarts and resumes via `Command(resume={"approved_ids": [...]})`.
* **Node wrapper** – each node records an event (agent, node, status, duration,
  message) used by the Agent Monitor; `LLMUnavailable` degrades the run instead
  of crashing it; other exceptions set `_halt` and end the run as `failed`.
* **Retries** – bounded by `max_debug_retries` (code failures) and
  `max_revisions` (critic-requested revisions). The recursion limit is 150.

## 3. Agents

| Agent | Module | Responsibilities | Grounding / safety |
|---|---|---|---|
| Literature Reviewer | `agents/literature.py` | arXiv + PubMed search, dedup, cite keys, PDF download (magic-byte + size checks), text/section extraction, figure/table extraction, Gemini-vision interpretation, chunking + embedding into ChromaDB, per-paper structured analysis, gap identification | Gaps without evidence from a known `paper_id` are dropped; unknown ids stripped from the summary |
| Hypothesis Generator | `agents/hypothesis.py` | Falsifiable hypotheses with H0, variables, methodology, proxy limitations; ranking | Must cite retrieved papers (else dropped). Novelty = mean(LLM estimate, embedding novelty `1 − max cos-sim` to the corpus) |
| Code Executor | `agents/executor.py` | Experiment design, code generation under a strict result contract, sandbox execution, LLM-driven debugging, reward | Static AST check → Docker sandbox; code never runs on the host |
| Critic | `agents/critic.py` | Paired t-test / Wilcoxon (or Welch / Mann-Whitney), t- and bootstrap CIs, Cohen's d/dz, leakage heuristics, LLM methodology review, revise/accept | Numbers are computed by SciPy, not the LLM; leakage forces a revision while budget lasts |
| Synthesis | `agents/synthesis.py` | Full paper: abstract → conclusion, hypothesis & results tables, experiment + literature figures, references | Tables generated from statistics; invalid citations removed; decimals absent from the facts flagged as `unverified_numbers`; explicit statement when no experiment ran |

### Experiment result contract
Generated scripts must print one line `SCIDISCOVERY_RESULT: {json}` with
`metric`, `higher_is_better`, `baseline_scores`, `proposed_scores` (paired, ≥5
folds/seeds), dataset and protocol, and save at least one PNG figure. The
contract is validated (`stats.validate_result`) before evaluation.

### Reward signal
`stats.compute_reward`: −1 for failed/invalid runs; otherwise
`tanh(5 · relative_improvement)`, halved if not significant, minus 0.25 per
leakage flag (max 0.5). Across critic revisions the best-reward valid
iteration is kept as the hypothesis outcome, so a revision that makes things
worse cannot overwrite a better result.

## 4. Secure execution

`sandbox/docker_executor.py` runs `python /workspace/code/experiment.py` in
`scidiscovery-sandbox:latest` (`sandbox/Dockerfile`) with:

| Control | Flag |
|---|---|
| No network | `--network none` |
| Immutable root FS | `--read-only`, `--tmpfs /tmp:rw,size=512m` |
| Filesystem isolation | code mounted `:ro`, only `/workspace/output` writable |
| Resources | `--memory`, `--memory-swap` (= memory, no swap), `--cpus`, `--pids-limit` |
| Privileges | `--cap-drop ALL`, `--security-opt no-new-privileges`, `--user 65534:65534` |
| Time | wall-clock timeout then `docker kill` |

Before Docker, `sandbox/code_safety.py` rejects blocked modules (subprocess,
socket, requests, urllib, ctypes …), `eval/exec/__import__`, `os.system`-style
calls, dunder escapes and network dataset fetchers. If Docker or the image is
missing the executor returns `sandbox_unavailable` and **does not execute**.

## 5. Multimodal pipeline

1. PyMuPDF finds caption blocks (`Figure n` / `Table n`).
2. Figures: nearest raster image above the caption; if none, the region above the
   caption is rendered (vector graphics). Large uncaptioned images are kept too.
3. Tables: `page.find_tables()` → Markdown + rendered PNG.
4. Gemini vision returns `figure_type, description, interpretation, key_values,
   quality` (prompted to report only legible values).
5. Figure records (paper, page, caption, analysis) go to SQLite **and** ChromaDB
   (`kind="figure"`), so retrieval can surface figures, and synthesis can embed
   interpreted literature figures with page-level attribution.

## 6. Persistence

| Store | Content |
|---|---|
| `data/scidiscovery.db` | runs, papers (+analysis), hypotheses, experiments (code, logs, results, reward), figures, events, LLM usage/cost |
| `data/checkpoints.db` | LangGraph checkpoints per run |
| `data/chroma/` | ChromaDB collection `scidiscovery` (cosine, all-MiniLM-L6-v2 embeddings) with `run_id/paper_id/kind/page` metadata |
| `data/runs/<id>/` | `pdfs/`, `text/`, `figures/`, `experiments/<hyp>_it<i>_a<j>/{code,output}`, `report/{report.tex,pdf,html,json}` |

## 7. API surface (FastAPI)

`GET /health` · `GET /defaults` · `GET /workflow/graph` · `POST /runs` ·
`GET /runs` · `GET|DELETE /runs/{id}` · `POST /runs/{id}/approve` ·
`GET /runs/{id}/{papers|hypotheses|experiments|figures|events|usage|report}` ·
`GET /runs/{id}/search?q=` (RAG) · `GET /runs/{id}/report/{pdf|tex|html}` ·
`GET /runs/{id}/file?path=` (restricted to the run directory) · `GET /usage`.

Runs execute in a 2-worker thread pool; run status is persisted so the
dashboard polls real state. Runs that were mid-flight when the server stopped
are marked `interrupted` on startup.
