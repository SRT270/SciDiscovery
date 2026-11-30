# Evaluation Report

Environment: Windows 11, Python 3.11.9, CPU-only torch, no Docker installed,
Tectonic 0.17.0 LaTeX engine, Gemini via `google-genai` (model
`gemini-3.6-flash` with failover to `3.8-flash`, `3.7-flash`, `3.5-flash-lite`).

## 1. Automated tests

`pytest` (offline, deterministic) — **52 passed**.

| File | Covers |
|---|---|
| `test_stats.py` (12) | paired t / Wilcoxon / Welch / Mann-Whitney selection, bootstrap & t CIs, lower-is-better sign handling, zero-variance and invalid input, leakage heuristics (full-dataset scaler, fit on test, perfect scores), result-contract validation, reward shaping |
| `test_sandbox.py` (9) | AST safety checks (blocked modules, `os.system`, `eval`, dunder escapes, network dataset fetchers, missing result marker, syntax errors), result parsing, **Docker isolation flags present** (`--network none`, `--read-only`, `--cap-drop ALL`, `no-new-privileges`, memory/swap/pids limits, non-root user, `:ro` code mount), refusal to execute without Docker, Dockerfile sanity |
| `test_literature.py` (4) | arXiv Atom and PubMed EFetch XML parsing (structured abstracts, PMC → Europe PMC PDF link), query building, unique cite keys |
| `test_pdf_rag.py` (4) | PDF section splitting, captioned raster-figure extraction with page numbers, List-of-Figures rejection, caption regex, chunking, ChromaDB run-scoped queries, similarity, deletion and persistence across re-open |
| `test_reports.py` (4) | LaTeX escaping blocks command injection (`\input{...}`), only valid citation keys become `\cite`, LaTeX/HTML rendering, PDF fallback renderer |
| `test_llm.py` (8) | Gemini failover on 503/504/429 (incl. a quota message containing "403" digits), status-code-based auth detection, no retry on auth errors, model-not-found fall-through, all-models-failed error, missing key, tolerant JSON extraction |
| `test_workflow.py` (7) | **full LangGraph pipeline**: approval interrupt → resume from a *new* runner (checkpoint persistence) → auto-debug after a failing first attempt → statistics → critic → report; hallucinated hypotheses/gaps/citations dropped; invented numbers flagged; critic revision loop; Docker-unavailable path; LLM-unavailable path; no-papers failure; resume-state validation |
| `test_api.py` (3) | `/health`, request validation, end-to-end run via HTTP incl. approval, search, report PDF/TeX download, path-traversal protection, deletion |
| `test_repo_hygiene.py` (1) | no mis-encoded source files |

`pytest -m live` (real services) on this machine:

| Test | Result |
|---|---|
| arXiv live search | **passed** |
| PubMed live search | **passed** |
| Gemini live JSON call | **passed** (after switching from `gemini-2.5-flash`, which is no longer offered to new keys) |
| Gemini vision | **verified manually**: read "0.81" / "0.87" AUC bars correctly from a generated chart |
| Docker sandbox live | **skipped** — Docker is not installed on this machine |

## 2. End-to-end run

Two real runs were made on the topic *probability calibration of ML classifiers
for clinical risk prediction*. [SAMPLE_RUN.md](SAMPLE_RUN.md) holds the full trace
of the second one (after the fixes below).

**Run 1** (`20261129-223709-56df5e`, 17 min):
* 8 papers (4 arXiv, 4 PubMed), 4 full-text PDFs, 267 passages embedded, 6
  figures/tables extracted and all 6 interpreted by the vision model (3 of them were
  List-of-Figures lines — see fixes).
* 3 evidence-grounded gaps; 3 hypotheses ranked; paused for approval; resumed with H1.
* Experiment designed (isotonic vs Platt recalibration under prevalence and covariate shift,
  30 seeds, ECE); a 186-line script was generated that passes the static safety check and
  the leakage heuristics.
* ~19 LLM calls, ~32k input / ~22k output tokens (≈ $0.07 estimated at the configured prices).
* Wall time dominated by Gemini capacity errors (503/504) and free-tier quota (429),
  absorbed by retry/failover.

**Run 2** (`20261129-230130-9bf898`, 2.6 min, after fixes):
* Same 8 papers; the 6 extracted figures/tables are now all genuine captioned
  figures/tables (pages 5–30); 4 of 6 interpreted (2 lost to the 429 misclassification
  fixed below).
* 3 gaps, 3 hypotheses; H2 ("Robustness of post-hoc calibration under covariate shift")
  approved; 187-line experiment script generated.

In both runs **the experiment was not executed**: Docker is not installed, so the executor
returned `sandbox_unavailable`, the Critic returned `inconclusive`, and the report states
that no experimental results exist. LaTeX compiled with Tectonic into a multi-page PDF
with citations, hypothesis table, reproduced literature figures/tables with page
attribution, and references.

### Issues found by the real run and fixed
| Observation | Fix |
|---|---|
| "List of Figures" lines (dot leaders, "Error! Bookmark not defined") extracted as figures | `is_toc_entry` filter; pages with ≥3 TOC lines yield no captions |
| Body text "Figure 1 shows …" treated as a caption | caption regex now requires a separator after the number |
| Values read by the vision model from a literature table were flagged as unverified numbers | numbers quoted in figure captions are now part of the allowed fact set |
| A trailing sentence period hid numbers from the fabrication check | number regex fixed (caught by the integration test) |
| 4 parallel LLM calls triggered 429 quota errors | `LLM_MAX_CONCURRENCY` (default 2) |
| Hypothesis table said "Tested: yes" for an experiment that never executed | column renamed to "Approved" |
| (re-run) 2 of 6 figure analyses failed: a 429 quota error whose text contained "403"-like digits was misread as an auth error and not retried | errors classified by HTTP status code (SDK `code` attribute); regression test added |

## 3. Quality and integrity measures (how claims stay grounded)

| Risk | Measure | Verified by |
|---|---|---|
| Hallucinated citations | `[@key]` restricted to retrieved papers; unknown removed and counted | `test_workflow`, `test_reports` |
| Ungrounded gaps / hypotheses | dropped unless they cite a retrieved `paper_id` | `test_workflow` |
| Invented numbers | results tables computed by SciPy; prose decimals not in facts → `unverified_numbers` | `test_workflow` |
| Claiming untested results | `experiments_executed` flag; prompt and template switch to "proposed, not confirmed" | sample run report |
| Data leakage | static heuristics + critic forces revision | `test_stats`, `test_workflow` |
| Unsafe generated code | AST pre-check + Docker isolation; refuses without Docker | `test_sandbox` |
| LaTeX injection | all model text escaped; only `\cite` is emitted from markers | `test_reports` |

## 4. Limitations and remaining configuration

1. **Docker is required to execute experiments.** On this machine it is not installed, so
   the sandbox path (container run, auto-debug on real tracebacks, statistics on real
   results) is verified only with unit tests and a fake sandbox, not end to end.
   Install Docker, run `python -m scidiscovery.cli build-sandbox`, then `pytest -m live`.
   The Dockerfile pins older library versions (scikit-learn 1.5, torch 2.4) that are known
   to exist; it has not been built here.
2. **Experiments are computational proxies.** The sandbox is offline, so experiments use
   scikit-learn bundled datasets or synthetic data, not the clinical datasets the papers
   discuss. Hypotheses carry a `proxy_limitations` field and reports should be read accordingly.
3. **Gemini availability.** Free-tier keys hit per-minute quotas, and several models were
   returning 503 during testing; runs slow down substantially (17 min for the sample).
   A paid key or fewer figures/papers reduces this. Cost figures are estimates based on
   `GEMINI_PRICE_*` settings, not billing data.
4. **Vision model.** Gemini vision is used (LLaVA was not installed); any client that implements
   `analyze_image` can be plugged in. Figure detection is caption-driven; uncaptioned vector
   graphics are missed, and vector figure crops can include nearby text.
5. **PubMed full text** is only available for open-access records with a PMCID (via Europe PMC);
   other PubMed papers are analysed from abstracts (`evidence_level: abstract only`).
6. **Leakage detection is heuristic** (pattern-based), not a proof of correctness.
7. **Concurrency.** The API runs at most 2 research runs in parallel in-process; a run that is
   executing when the server stops is marked `interrupted` (checkpoints persist, but automatic
   mid-node resumption is not implemented). Approval-paused runs do survive restarts.
8. **Windows long paths.** Deep project paths can break `pip install` unless long-path
   support is enabled or the venv lives at a short path.
