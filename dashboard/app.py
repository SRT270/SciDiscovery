"""SciDiscovery Streamlit dashboard. All data comes from the FastAPI backend.

Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

API = os.environ.get("SCIDISCOVERY_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="SciDiscovery", page_icon="🔬", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.sd-card {border: 1px solid rgba(128,128,128,.25); border-radius: 10px; padding: .8rem 1rem; margin-bottom: .6rem;}
.sd-muted {opacity: .7; font-size: .86rem;}
.sd-pill {display:inline-block; padding:.08rem .55rem; border-radius:999px; font-size:.78rem; font-weight:600;
          margin-right:.3rem; border:1px solid rgba(128,128,128,.35);}
.sd-ok {background:rgba(34,160,90,.15); color:#1f8a4c;} .sd-bad {background:rgba(214,60,60,.14); color:#c23b3b;}
.sd-run {background:rgba(40,110,230,.14); color:#2b6fd6;} .sd-wait {background:rgba(230,160,20,.16); color:#b07a00;}
.sd-step {display:inline-block; padding:.25rem .6rem; margin:.15rem; border-radius:6px; font-size:.8rem;
          border:1px solid rgba(128,128,128,.3);}
</style>""", unsafe_allow_html=True)

PIPELINE = [
    ("literature_search", "Literature discovery"), ("pdf_processing", "PDF extraction"),
    ("rag_indexing", "RAG indexing"), ("literature_analysis", "Gap identification"),
    ("hypothesis_generation", "Hypotheses"), ("hypothesis_approval", "Approval"),
    ("experiment_design", "Experiment design"), ("code_generation", "Code generation"),
    ("sandbox_execution", "Docker execution"), ("auto_debug", "Auto-debug"),
    ("statistical_evaluation", "Statistics"), ("critic_review", "Critic"), ("synthesis", "Synthesis/report"),
]
STATUS_CLASS = {"completed": "sd-ok", "failed": "sd-bad", "running": "sd-run", "awaiting_approval": "sd-wait",
                "waiting": "sd-wait", "queued": "sd-run", "interrupted": "sd-bad", "success": "sd-ok",
                "error": "sd-bad", "timeout": "sd-bad", "rejected": "sd-bad", "sandbox_unavailable": "sd-wait"}


# ------------------------------------------------------------------ API utils
def api(method: str, path: str, **kw):
    try:
        r = requests.request(method, API + path, timeout=kw.pop("timeout", 20), **kw)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except Exception:
                detail = r.text
            return None, f"{r.status_code}: {detail}"
        return (r.json() if "json" in r.headers.get("content-type", "") else r.content), None
    except requests.RequestException as e:
        return None, str(e)


def get(path: str, default=None):
    data, err = api("GET", path)
    return default if err else data


def pill(text: str, status: str | None = None) -> str:
    return f"<span class='sd-pill {STATUS_CLASS.get(status or text, '')}'>{text}</span>"


def fmt_ts(ts) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else "--"


def fetch_bytes(run_id: str, path: str):
    data, err = api("GET", f"/runs/{run_id}/file", params={"path": path})
    return None if err else data


# ------------------------------------------------------------------- sidebar
health, herr = api("GET", "/health", timeout=10)
with st.sidebar:
    st.title("🔬 SciDiscovery")
    st.caption("Autonomous multimodal scientific discovery agent")
    if herr:
        st.error(f"Backend unreachable at {API}\n\n{herr}\n\nStart it with `python -m scidiscovery.api.main`.")
        st.stop()
    comp = health["components"]
    st.markdown(
        pill("LLM " + ("ready" if comp["llm"]["available"] else "missing"), "completed" if comp["llm"]["available"] else "failed")
        + pill("Docker " + ("ready" if comp["docker_sandbox"]["docker"] and comp["docker_sandbox"]["image"] else "off"),
               "completed" if comp["docker_sandbox"]["docker"] and comp["docker_sandbox"]["image"] else "waiting")
        + pill("LaTeX " + ("ready" if comp["latex"]["available"] else "fallback"),
               "completed" if comp["latex"]["available"] else "waiting"),
        unsafe_allow_html=True)
    with st.expander("System details"):
        st.json(comp)

    SECTIONS = ["Research Workspace", "Literature Explorer", "Hypothesis Explorer", "Experiment Monitor",
                "Agent Monitor", "Multimodal Explorer", "Research Reports"]
    # deep links: ?section=agent-monitor&run=<run_id>
    qp_section = st.query_params.get("section", "").replace("-", " ").lower()
    default_idx = next((i for i, s in enumerate(SECTIONS) if s.lower() == qp_section), 0)
    section = st.radio("Section", SECTIONS, index=default_idx)
    runs = get("/runs?limit=100", []) or []
    run_labels = {r["id"]: f"{r['topic'][:38]} · {r['status']}" for r in runs}
    qp_run = st.query_params.get("run")
    if "run_id" not in st.session_state and runs:
        st.session_state.run_id = qp_run if qp_run in run_labels else runs[0]["id"]
    if runs:
        ids = list(run_labels)
        cur = st.session_state.get("run_id")
        idx = ids.index(cur) if cur in ids else 0
        st.session_state.run_id = st.selectbox("Research run", ids, index=idx, format_func=lambda i: run_labels[i])
    live = st.toggle("Live refresh", value=True, help="Poll the backend every 3 s while a run is active")

RUN_ID = st.session_state.get("run_id")
RUN = get(f"/runs/{RUN_ID}") if RUN_ID else None


def need_run():
    if not RUN:
        st.info("No research run selected yet. Start one in **Research Workspace**.")
        st.stop()


def run_header():
    st.markdown(f"**{RUN['topic']}** &nbsp; {pill(RUN['status'])} <span class='sd-muted'>run {RUN['id']} · "
                f"node: {RUN.get('current_node') or '--'}</span>", unsafe_allow_html=True)


def progress_panel(run_id: str):
    run = get(f"/runs/{run_id}") or {}
    events = get(f"/runs/{run_id}/events", []) or []
    last = {}
    for e in events:
        last[e["node"]] = e
    html = []
    for node, label in PIPELINE:
        e = last.get(node)
        cls = STATUS_CLASS.get(e["status"], "") if e else ""
        dur = f" {e['duration_s']:.1f}s" if e and e.get("duration_s") else ""
        html.append(f"<span class='sd-step {cls}'>{label}{dur}</span>")
    st.markdown(f"{pill(run.get('status', '?'))} " + " → ".join(html), unsafe_allow_html=True)
    done = sum(1 for n, _ in PIPELINE if n in last and last[n]["status"] == "completed")
    st.progress(min(1.0, done / len(PIPELINE)))
    if events:
        e = events[-1]
        st.caption(f"Latest: [{e['agent']}] {e['node']} - {e['status']} - {(e.get('message') or '')[:220]}")
    if run.get("error"):
        with st.expander("Errors / warnings", expanded=run.get("status") == "failed"):
            st.code(run["error"])


ACTIVE = bool(RUN and RUN["status"] in {"running", "queued"})
if hasattr(st, "fragment"):
    progress_fragment = st.fragment(run_every="3s" if (live and ACTIVE) else None)(progress_panel)
else:  # older streamlit
    progress_fragment = progress_panel

# ================================================================ sections
if section == "Research Workspace":
    st.header("Research Workspace")
    defaults = get("/defaults", {}) or {}
    with st.form("new_run"):
        topic = st.text_input("Research topic", placeholder="e.g. uncertainty calibration of gradient boosting on tabular medical data")
        c1, c2, c3 = st.columns(3)
        with c1:
            sources = st.multiselect("Sources", ["arxiv", "pubmed"], default=defaults.get("sources", ["arxiv", "pubmed"]))
            max_papers = st.slider("Papers to retrieve", 2, 30, defaults.get("max_papers", 10))
            max_pdfs = st.slider("Full-text PDFs to process", 0, 15, defaults.get("max_pdfs", 5))
        with c2:
            analyze_figures = st.checkbox("Analyse figures with vision model", defaults.get("analyze_figures", True))
            max_figures = st.slider("Max figures analysed", 0, 30, defaults.get("max_figures", 10))
            n_hyp = st.slider("Hypotheses to generate", 1, 8, defaults.get("n_hypotheses", 4))
        with c3:
            auto = st.checkbox("Auto-approve top hypotheses", defaults.get("auto_approve", False),
                               help="Otherwise the run pauses for your approval in Hypothesis Explorer")
            max_exp = st.slider("Hypotheses to test", 1, 4, defaults.get("max_experiments", 1))
            retries = st.slider("Auto-debug retries", 0, 6, defaults.get("max_debug_retries", 3))
            revisions = st.slider("Critic revision rounds", 0, 3, defaults.get("max_revisions", 1))
        submitted = st.form_submit_button("🚀 Start research", type="primary")
    if submitted:
        payload = {"topic": topic, "params": {
            "sources": sources, "max_papers": max_papers, "max_pdfs": max_pdfs, "download_pdfs": max_pdfs > 0,
            "analyze_figures": analyze_figures, "max_figures": max_figures, "n_hypotheses": n_hyp,
            "auto_approve": auto, "max_experiments": max_exp, "max_debug_retries": retries, "max_revisions": revisions}}
        data, err = api("POST", "/runs", json=payload)
        if err:
            st.error(err)
        else:
            st.session_state.run_id = data["run_id"]
            st.success(f"Run {data['run_id']} started")
            time.sleep(0.8)
            st.rerun()

    if RUN:
        st.subheader("Current run")
        run_header()
        progress_fragment(RUN_ID)
        c = RUN.get("counts", {})
        m = st.columns(4)
        m[0].metric("Papers", c.get("papers", 0)); m[1].metric("Figures/tables", c.get("figures", 0))
        m[2].metric("Hypotheses", c.get("hypotheses", 0)); m[3].metric("Experiment runs", c.get("experiments", 0))
        if RUN["status"] == "awaiting_approval":
            st.warning("This run is waiting for hypothesis approval → open **Hypothesis Explorer**.")

    st.subheader("Research history")
    if runs:
        df = pd.DataFrame([{"run": r["id"], "topic": r["topic"], "status": r["status"],
                            "started": fmt_ts(r["created_at"]), "updated": fmt_ts(r["updated_at"])} for r in runs])
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.caption("No runs yet.")

elif section == "Literature Explorer":
    st.header("Literature Explorer")
    need_run(); run_header()
    papers = get(f"/runs/{RUN_ID}/papers", []) or []
    if RUN.get("literature_summary"):
        with st.expander("State-of-the-art synthesis", expanded=True):
            st.write(RUN["literature_summary"])
    gaps = RUN.get("gaps") or []
    if gaps:
        st.subheader(f"Research gaps ({len(gaps)})")
        for g in gaps:
            with st.expander(f"{g['id']} · {g['title']}  ({g.get('type', '')})"):
                st.write(g["description"])
                for e in g.get("evidence", []):
                    st.markdown(f"- `{e['paper_id']}` — {e.get('finding', '')}")

    st.subheader("Semantic search (RAG over abstracts, full text and figures)")
    q = st.text_input("Query the run's vector store", key="ragq")
    kind = st.selectbox("Restrict to", ["all", "abstract", "chunk", "figure"], index=0)
    if q:
        params = {"q": q, "k": 8} | ({} if kind == "all" else {"kind": kind})
        hits, err = api("GET", f"/runs/{RUN_ID}/search", params=params)
        if err:
            st.error(err)
        for h in hits or []:
            md = h["metadata"]
            st.markdown(f"<div class='sd-card'><b>{md.get('paper_id')}</b> · {md.get('kind')} · page {md.get('page')} · "
                        f"score {h['score']:.3f}<br><span class='sd-muted'>{h['text'][:600]}</span></div>",
                        unsafe_allow_html=True)

    st.subheader(f"Papers ({len(papers)})")
    flt = st.text_input("Filter by title/author", key="pf")
    src = st.multiselect("Source", ["arxiv", "pubmed"], default=["arxiv", "pubmed"])
    for p in papers:
        if p["source"] not in src:
            continue
        if flt and flt.lower() not in (p["title"] + " ".join(p.get("authors") or [])).lower():
            continue
        a = p.get("analysis") or {}
        badge = "📄 full text" if p.get("pdf_path") else "📝 abstract"
        with st.expander(f"{p['title']} ({p.get('year')}) — {badge}"):
            st.markdown(f"**Authors:** {', '.join((p.get('authors') or [])[:8])}  \n**Venue:** {p.get('venue')}  \n"
                        f"**ID:** `{p['paper_id']}` · [link]({p['url']})" + (f" · DOI {p['doi']}" if p.get("doi") else ""))
            t1, t2, t3 = st.tabs(["Summary", "Abstract", "Citation"])
            with t1:
                if a.get("summary"):
                    st.write(a["summary"])
                for k in ("methodology", "results", "conclusions"):
                    if a.get(k):
                        st.markdown(f"**{k.title()}:** {a[k]}")
                if a.get("limitations"):
                    st.markdown("**Limitations:**\n" + "\n".join(f"- {x}" for x in a["limitations"]))
                st.caption(f"Evidence level: {a.get('evidence_level', '--')}")
            with t2:
                st.write(p.get("abstract"))
            with t3:
                bib = (f"@article{{{p.get('cite_key')},\n  title={{{p['title']}}},\n  author={{{' and '.join(p.get('authors') or [])}}},\n"
                       f"  year={{{p.get('year')}}},\n  journal={{{p.get('venue')}}},\n  url={{{p.get('url')}}}"
                       + (f",\n  doi={{{p['doi']}}}" if p.get("doi") else "") + "\n}")
                st.code(bib, language="bibtex")

elif section == "Hypothesis Explorer":
    st.header("Hypothesis Explorer")
    need_run(); run_header()
    hyps = get(f"/runs/{RUN_ID}/hypotheses", []) or []
    if not hyps:
        st.info("No hypotheses yet.")
        st.stop()
    df = pd.DataFrame([{"id": h["id"], "score": h["score"], "feasibility": h["scores"]["feasibility"],
                        "evidence": h["scores"]["evidence"], "novelty": h["scores"]["novelty"],
                        "approved": h["approved"], "title": h["title"]} for h in hyps])
    c1, c2 = st.columns([3, 2])
    c1.dataframe(df, use_container_width=True, hide_index=True)
    c2.bar_chart(df.set_index("id")[["feasibility", "evidence", "novelty"]], stack=False)

    if RUN["status"] == "awaiting_approval":
        st.subheader("Approve hypotheses for experimentation")
        maxk = RUN["params"].get("max_experiments", 1)
        sel = st.multiselect(f"Select up to {maxk}", [h["id"] for h in hyps], default=[hyps[0]["id"]],
                             max_selections=maxk, format_func=lambda i: f"{i} · " + next(h["title"] for h in hyps if h["id"] == i))
        if st.button("✅ Approve and run experiments", type="primary", disabled=not sel):
            data, err = api("POST", f"/runs/{RUN_ID}/approve", json={"approved_ids": sel})
            st.error(err) if err else st.success("Approved - experiments are running")
            time.sleep(1); st.rerun()

    st.subheader("Compare")
    pick = st.multiselect("Hypotheses", [h["id"] for h in hyps], default=[h["id"] for h in hyps[:2]])
    cols = st.columns(max(1, len(pick)))
    for col, hid in zip(cols, pick):
        h = next(x for x in hyps if x["id"] == hid)
        with col:
            st.markdown(f"#### {h['id']} {'✅' if h['approved'] else ''}  \n**{h['title']}**")
            st.markdown(f"> {h['statement']}")
            st.markdown(f"**H0:** {h.get('null_hypothesis', '')}")
            st.markdown(f"**Research question:** {h.get('research_question', '')}")
            st.markdown(f"**IV:** {', '.join(h.get('independent_variables', []))}  \n**DV:** {', '.join(h.get('dependent_variables', []))}"
                        f"  \n**Controls:** {', '.join(h.get('controlled_variables', []))}")
            st.markdown(f"**Methodology:** {h.get('methodology', '')}")
            st.markdown(f"**Proxy limitations:** {h.get('proxy_limitations', '')}")
            st.markdown(f"**Grounding:** {', '.join(f'`{p}`' for p in h['supporting_paper_ids'])} — {h.get('rationale', '')}")
            st.json(h["scores"], expanded=False)

elif section == "Experiment Monitor":
    st.header("Experiment Monitor")
    need_run(); run_header()
    progress_fragment(RUN_ID)
    exps = get(f"/runs/{RUN_ID}/experiments", []) or []
    outcomes = RUN.get("critic") or []
    for o in outcomes:
        ev, rv = o.get("evaluation") or {}, o.get("review") or {}
        st.subheader(f"{o['hyp_id']} — critic verdict: {rv.get('verdict', '--')}")
        if ev.get("evaluable"):
            s = ev["statistics"]
            m = st.columns(5)
            m[0].metric(f"Baseline {ev.get('metric')}", f"{s['baseline_mean']:.4f}")
            m[1].metric(f"Proposed {ev.get('metric')}", f"{s['proposed_mean']:.4f}", f"{s['mean_difference']:+.4f}")
            m[2].metric("p-value", f"{s['primary_p_value']:.4g}" if s.get("primary_p_value") is not None else "--")
            ci = s.get("diff_ci95_bootstrap")
            m[3].metric("Diff 95% CI", f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "--")
            m[4].metric("Reward", o.get("reward"))
            if ev.get("leakage_flags"):
                st.warning("Leakage / methodology flags:\n" + "\n".join(f"- {x}" for x in ev["leakage_flags"]))
            with st.expander("Full statistics"):
                st.json(s)
        else:
            st.info(ev.get("reason", "not evaluable"))
        if rv.get("summary"):
            st.markdown(f"**Critic:** {rv['summary']}")
        if rv.get("issues"):
            st.markdown("**Issues:**\n" + "\n".join(f"- {i}" for i in rv["issues"]))
    if exps:
        st.subheader("Execution attempts")
        df = pd.DataFrame([{"id": e["id"], "hyp": e["hyp_id"], "iteration": e["iteration"], "attempt": e["attempt"],
                            "status": e["status"], "reward": e["reward"], "duration_s": e["duration_s"]} for e in exps])
        st.dataframe(df, use_container_width=True, hide_index=True)
        if len(exps) > 1:
            st.line_chart(df.set_index("id")["reward"])
        choice = st.selectbox("Inspect attempt", [e["id"] for e in exps], index=len(exps) - 1)
        e = next(x for x in exps if x["id"] == choice)
        st.markdown(pill(e["status"]), unsafe_allow_html=True)
        t1, t2, t3, t4, t5 = st.tabs(["Code", "stdout", "stderr / errors", "Result", "Design & artifacts"])
        t1.code(e.get("code") or "", language="python")
        t2.code(e.get("stdout") or "(empty)")
        t3.code(e.get("stderr") or "(empty)")
        t4.json(e.get("result") or {})
        with t5:
            st.json(e.get("design") or {})
            for a in e.get("artifacts") or []:
                if a.lower().endswith(".png"):
                    b = fetch_bytes(RUN_ID, a)
                    if b:
                        st.image(b, caption=os.path.basename(a))
    else:
        st.caption("No experiments executed yet.")

elif section == "Agent Monitor":
    st.header("Agent Monitor")
    need_run(); run_header()
    progress_fragment(RUN_ID)
    events = get(f"/runs/{RUN_ID}/events", []) or []
    usage = get(f"/runs/{RUN_ID}/usage", {}) or {}
    by = pd.DataFrame(usage.get("by_agent") or [])
    m = st.columns(4)
    m[0].metric("LLM calls", int(by["calls"].sum()) if not by.empty else 0)
    m[1].metric("Input tokens", f"{int(by['input_tokens'].sum()):,}" if not by.empty else 0)
    m[2].metric("Output tokens", f"{int(by['output_tokens'].sum()):,}" if not by.empty else 0)
    m[3].metric("Est. cost (USD)", f"${by['cost_usd'].sum():.4f}" if not by.empty else "$0")
    if events:
        ev = pd.DataFrame(events)
        ev["started"] = ev["started_at"].map(fmt_ts)
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Time per agent (s)")
            st.bar_chart(ev.groupby("agent")["duration_s"].sum())
        with c2:
            st.subheader("LLM cost per agent (USD)")
            if not by.empty:
                st.bar_chart(by.set_index("agent")["cost_usd"])
        st.subheader("Workflow timeline")
        st.dataframe(ev[["started", "agent", "node", "status", "duration_s", "message"]],
                     use_container_width=True, hide_index=True)
    if not by.empty:
        st.subheader("Usage by agent")
        st.dataframe(by, use_container_width=True, hide_index=True)
    with st.expander("LangGraph workflow (Mermaid)"):
        g = get("/workflow/graph", {}) or {}
        st.code(g.get("mermaid", ""), language="text")

elif section == "Multimodal Explorer":
    st.header("Multimodal Explorer")
    need_run(); run_header()
    figs = get(f"/runs/{RUN_ID}/figures", []) or []
    papers = {p["paper_id"]: p for p in (get(f"/runs/{RUN_ID}/papers", []) or [])}
    if not figs:
        st.info("No figures extracted for this run (enable PDF processing and figure analysis).")
        st.stop()
    kinds = st.multiselect("Type", ["figure", "table"], default=["figure", "table"])
    only = st.checkbox("Only figures with vision interpretation", value=False)
    figs = [f for f in figs if f["kind"] in kinds and (not only or (f.get("analysis") or {}).get("interpretation"))]
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, f in zip(cols, figs[i:i + 2]):
            with col, st.container(border=True):
                p = papers.get(f["paper_id"], {})
                st.markdown(f"**{f['kind'].title()} · page {f['page']}** — {p.get('title', f['paper_id'])[:90]}")
                if f.get("image_path"):
                    b = fetch_bytes(RUN_ID, f["image_path"])
                    if b:
                        st.image(b, use_container_width=True)
                if f.get("caption"):
                    st.caption(f["caption"][:400])
                a = f.get("analysis") or {}
                if a.get("error"):
                    st.warning(f"Vision analysis unavailable: {a['error'][:150]}")
                elif a:
                    st.markdown(f"**Type:** {a.get('figure_type', '--')} · **Quality:** {a.get('quality', '--')}")
                    st.markdown(f"**Description:** {a.get('description', '')}")
                    st.markdown(f"**Interpretation:** {a.get('interpretation', '')}")
                    if a.get("key_values"):
                        st.markdown("**Key values:** " + "; ".join(map(str, a["key_values"]))[:400])
                if f.get("table_md"):
                    with st.expander("Extracted table"):
                        st.markdown(f["table_md"])

elif section == "Research Reports":
    st.header("Research Reports")
    need_run(); run_header()
    rep = RUN.get("report")
    if not rep:
        st.info("The report is generated in the final Synthesis stage.")
        st.stop()
    files = rep.get("files", {})
    integ = rep.get("integrity", {})
    st.subheader(rep.get("title"))
    m = st.columns(4)
    m[0].metric("PDF renderer", files.get("pdf_renderer", "--"))
    m[1].metric("Experiments executed", "yes" if integ.get("experiments_executed") else "no")
    m[2].metric("Invalid citations removed", integ.get("dropped_invalid_citations", 0))
    m[3].metric("Unverified numbers flagged", len(integ.get("unverified_numbers") or []))
    if integ.get("unverified_numbers"):
        st.warning("Numbers in the prose not found in the computed facts: " + ", ".join(integ["unverified_numbers"][:20]))
    c1, c2, c3 = st.columns(3)
    pdf, err = api("GET", f"/runs/{RUN_ID}/report/pdf", timeout=60)
    if pdf and not err:
        c1.download_button("⬇️ Download PDF", pdf, file_name=f"scidiscovery_{RUN_ID}.pdf", mime="application/pdf")
    tex, err = api("GET", f"/runs/{RUN_ID}/report/tex")
    if tex and not err:
        c2.download_button("⬇️ Download LaTeX", tex, file_name=f"scidiscovery_{RUN_ID}.tex", mime="application/x-tex")
    html_doc, err = api("GET", f"/runs/{RUN_ID}/report/html")
    if html_doc and not err:
        c3.download_button("⬇️ Download HTML", html_doc, file_name=f"scidiscovery_{RUN_ID}.html", mime="text/html")
        st.subheader("Preview")
        components.html(html_doc.decode("utf-8") if isinstance(html_doc, bytes) else str(html_doc), height=900, scrolling=True)
    if not files.get("latex_compiled"):
        with st.expander("LaTeX compilation log"):
            st.code(files.get("latex_log") or "no LaTeX engine available")

# Whole-page refresh for sections without a fragment while a run is active
if live and ACTIVE and not hasattr(st, "fragment"):
    time.sleep(3)
    st.rerun()
