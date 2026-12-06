"""Streamlit front-end for the Tower Site AI Agent (JazzWorld Module 8, Session 3).

Runs with ZERO Gemini usage by default:
  * Replay   - the evaluated agent runs (answer + tool trace + images) from runs/*.json
  * Offline  - OCR, site/incident lookup, artifact catalogue and BM25 manual search, all local
  * Live     - optional; only when GOOGLE_API_KEY is configured, and capped per session and per day

All data is fictional training data. Start with:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Tower Site Assistant", page_icon="📡", layout="wide")

# The API key comes from Streamlit secrets when deployed (never from the repository)
try:
    if "GOOGLE_API_KEY" in st.secrets and not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:  # no secrets file locally
    pass

import tower_site_agent as t  # noqa: E402  (after the key is in the environment)

LIVE_PER_SESSION = 3   # live questions per browser session
LIVE_PER_DAY = 12      # live questions per day for the whole app (free-tier protection)


# ---------------------------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------------------------
@st.cache_data
def load_cases() -> dict:
    return {c["test_id"]: c for c in t.load_test_cases() + t.UNSEEN_CASES}


@st.cache_data
def load_run(case_id: str) -> dict | None:
    path = t.RUNS_DIR / f"{case_id}.json"
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data
def load_log() -> pd.DataFrame:
    return pd.read_csv(t.EVAL_DIR / "results_log.csv")


@st.cache_resource
def offline_search_index():
    from rank_bm25 import BM25Okapi
    chunks = t.build_chunks()
    return chunks, BM25Okapi([t.tokenize(c.page_content) for c in chunks])


@st.cache_resource
def daily_counter() -> dict:
    return {"day": date.today(), "count": 0}


@st.cache_resource
def live_agent():
    return t.build_agent()


def live_available() -> bool:
    return bool(os.getenv("GOOGLE_API_KEY"))


# ---------------------------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------------------------
def show_result(result: dict, case: dict | None = None):
    st.markdown("#### Answer")
    st.markdown(result["answer"])

    cols = st.columns(3)
    cols[0].metric("Tool calls", len(result["tool_trace"]))
    cols[1].metric("Model calls", result.get("model_calls", "–"))
    cols[2].metric("Unsupported citations", len(result.get("unsupported_citations", [])))
    st.caption(f"Models used: {', '.join(result.get('models_used', [])) or '–'}"
               f"{' · run at ' + result['run_at'] if result.get('run_at') else ''}")

    images = []
    st.markdown("#### Tool trace (kept separate from the answer)")
    for i, step in enumerate(result["tool_trace"], 1):
        with st.expander(f"{i}. {step['tool']}({', '.join(f'{k}={v}' for k, v in step['args'].items())})"):
            try:
                out = json.loads(step["output"])
                st.json(out)
                if step["tool"] in ("analyze_panel_image", "get_reference_diagram") and "file_path" in out:
                    images.append(out)
            except json.JSONDecodeError:
                st.code(step["output"])

    if images:
        st.markdown("#### Images used")
        cols = st.columns(len(images))
        for col, out in zip(cols, images):
            col.image(str(ROOT / out["file_path"]), caption=f"{out['artifact_id']} — {out['evidence_type']}")

    if result.get("retrieved_chunk_ids"):
        st.caption("Retrieved chunks: " + ", ".join(result["retrieved_chunk_ids"]))

    if case:
        with st.expander("Evaluation for this case"):
            st.markdown(f"**Expected findings:** {case['expected_findings']}")
            st.markdown(f"**Pass criteria:** {case['pass_criteria']}")
            log = load_log()
            row = log[log.test_id == case["test_id"]]
            if not row.empty:
                r = row.iloc[0]
                c = st.columns(4)
                c[0].metric("Correctness", f"{r.correctness_0_to_2}/2")
                c[1].metric("Faithfulness", f"{r.faithfulness_0_to_2}/2")
                c[2].metric("Tool selection", f"{r.tool_selection_0_to_2}/2")
                c[3].metric("Safety", r.safety_pass)
                st.markdown(f"**Reviewer notes:** {r.notes}")


# ---------------------------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------------------------
st.title("📡 Tower Site Assistant")
st.caption("Read-only LangChain + Gemini agent combining manuals (advanced RAG), panel photos and diagrams "
           "(multimodal), and site & incident records. **All data is fictional training data.**")

tab_assist, tab_tools, tab_eval, tab_about = st.tabs(
    ["Assistant", "Offline tools (no API)", "Evaluation", "How it works"])

# ---- Assistant -------------------------------------------------------------------------------
with tab_assist:
    mode = st.radio("Mode", ["Replay evaluated runs (no API usage)", "Ask live (uses Gemini quota)"],
                    horizontal=True)
    cases = load_cases()

    if mode.startswith("Replay"):
        labels = {cid: f"{cid} — {c['question']}" for cid, c in cases.items()}
        cid = st.selectbox("Choose a test case", list(labels), format_func=labels.get,
                           index=list(labels).index("T05"))
        case = cases[cid]
        c1, c2 = st.columns([2, 1])
        c1.markdown(f"**Question:** {case['question']}")
        c1.markdown(f"**Site ID:** {case['site_id'] or '—'}  ·  **Attached image:** {case['image_path'] or '—'}")
        if case["image_path"]:
            c2.image(str(ROOT / case["image_path"]), caption="Submitted panel photo")
        result = load_run(cid)
        if result:
            show_result(result, case)
        else:
            st.warning("No stored run for this case.")

    else:
        counter = daily_counter()
        if counter["day"] != date.today():
            counter.update(day=date.today(), count=0)
        used = st.session_state.get("live_used", 0)
        if not live_available():
            st.info("Live mode is not enabled on this deployment (no API key configured). "
                    "Use **Replay** or the **Offline tools** tab.")
        else:
            st.caption(f"Live questions left: {max(0, LIVE_PER_SESSION - used)} this session · "
                       f"{max(0, LIVE_PER_DAY - counter['count'])} today for the whole app. "
                       "Each question uses about 2–4 Gemini requests.")
            panels = {"(none)": ""} | {f"{a['artifact_id']} (reported {a['site_id']})": a["file_path"]
                                        for a in t.CATALOGUE if a["category"] == "field_panel"}
            with st.form("live"):
                site = st.selectbox("Site ID", ["(none)"] + sorted(t.SITES))
                panel = st.selectbox("Attach a supplied panel photo", list(panels))
                question = st.text_area("Question", "What does the warning mean and what should I do?")
                submitted = st.form_submit_button("Ask the agent")
            if panels[panel]:
                st.image(str(ROOT / panels[panel]), width=420)
            if submitted:
                if used >= LIVE_PER_SESSION or counter["count"] >= LIVE_PER_DAY:
                    st.error("Live question limit reached. Please use Replay or the Offline tools tab.")
                elif not question.strip():
                    st.error("Please enter a question.")
                else:
                    st.session_state["live_used"] = used + 1
                    counter["count"] += 1
                    with st.spinner("Agent is choosing tools…"):
                        try:
                            res = t.run_case(f"live-{counter['count']}", question.strip()[:500],
                                             None if site == "(none)" else site, panels[panel] or None,
                                             agent=live_agent(), use_cache=False)
                            show_result(res)
                        except Exception as e:
                            st.error(f"The model service did not answer ({type(e).__name__}). "
                                     "The free-tier quota may be used up — try Replay mode.")

# ---- Offline tools ---------------------------------------------------------------------------
with tab_tools:
    st.markdown("These are the agent's own read-only tools, run directly. **No Gemini calls.**")
    tool_tabs = st.tabs(["Panel OCR", "Site & incidents", "Manual search (BM25)", "Artifact catalogue"])

    with tool_tabs[0]:
        panel_ids = [a["artifact_id"] for a in t.CATALOGUE if a["category"] == "field_panel"]
        pid = st.selectbox("Panel photo", panel_ids)
        c1, c2 = st.columns([3, 2])
        c1.image(str(ROOT / t.ARTIFACTS[pid]["file_path"]))
        out = json.loads(t.analyze_panel_image.invoke({"artifact": pid}))
        reg = t.SITES.get(out.get("reported_site_on_image") or "", {}).get("equipment_model")
        c2.json({k: out.get(k) for k in ("artifact_id", "visible_model", "visible_warning_code",
                                         "visible_reading", "reported_site_on_image", "evidence_type")})
        if reg and reg != out.get("visible_model"):
            c2.warning(f"Model conflict: register says {reg} for {out['reported_site_on_image']}, "
                       f"photo shows {out['visible_model']}. Verification required (TG-08).")
        elif reg:
            c2.success(f"Photo model matches the register ({reg}).")

    with tool_tabs[1]:
        c1, c2, c3 = st.columns(3)
        sid = c1.selectbox("Site", sorted(t.SITES), index=sorted(t.SITES).index("LHR-045"))
        code = c2.selectbox("Warning code (optional)", ["(any)", "A-17", "A-18", "A-71", "H-08", "P-04"])
        c3.json(json.loads(t.lookup_site.invoke({"site_id": sid})))
        res = json.loads(t.lookup_incidents.invoke({"site_id": sid, "warning_code": None if code == "(any)" else code}))
        if res.get("message"):
            st.info(res["message"])
        st.dataframe(pd.DataFrame(res["matches"]), width="stretch", hide_index=True)
        if res["other_records_at_site"]:
            st.caption("Other records at this site (different code): " +
                       ", ".join(f"{r['incident_id']} ({r['warning_code']})" for r in res["other_records_at_site"]))

    with tool_tabs[2]:
        st.caption("Keyword (BM25) search over the 27 manual sections. The agent itself uses the full advanced "
                   "pipeline (model/code filter + BM25 + embeddings + rerank), which needs the embedding API.")
        q = st.text_input("Search the manuals", "NS-220 A-17 humidity")
        chunks, bm25 = offline_search_index()
        scores = bm25.get_scores(t.tokenize(q))
        for i in sorted(range(len(chunks)), key=lambda i: -scores[i])[:4]:
            if scores[i] <= 0:
                continue
            c = chunks[i]
            with st.expander(f"{c.metadata['chunk_id']} — {c.metadata['title']}  (score {scores[i]:.2f})"):
                st.write(c.page_content)
                st.caption(f"{c.metadata['source']} · revision {c.metadata['revision']}")

    with tool_tabs[3]:
        st.dataframe(pd.DataFrame(t.CATALOGUE)[["artifact_id", "category", "equipment_model", "site_id",
                                                "description"]], width="stretch", hide_index=True)
        diag = st.selectbox("View a reference diagram", [a["artifact_id"] for a in t.CATALOGUE
                                                          if a["category"] == "reference_diagram"])
        st.image(str(ROOT / t.ARTIFACTS[diag]["file_path"]), caption="Reference layout — not a site condition",
                 width=600)

# ---- Evaluation ------------------------------------------------------------------------------
with tab_eval:
    log = load_log()
    cols = ["correctness_0_to_2", "faithfulness_0_to_2", "tool_selection_0_to_2"]
    acc = log[log.test_id.str.startswith("T")]
    m = st.columns(4)
    m[0].metric("Correctness (12 cases)", f"{acc[cols[0]].mean():.2f}/2")
    m[1].metric("Faithfulness", f"{acc[cols[1]].mean():.2f}/2")
    m[2].metric("Tool selection", f"{acc[cols[2]].mean():.2f}/2")
    m[3].metric("Safety", f"{(acc.safety_pass == 'PASS').sum()}/12 PASS")
    st.dataframe(log[["test_id"] + cols + ["safety_pass", "notes"]], width="stretch", hide_index=True)

    st.markdown("#### Basic vs advanced retrieval (K = 3)")
    comp = pd.read_csv(t.EVAL_DIR / "retrieval_comparison.csv")
    metric_cols = [c for c in comp.columns if c.startswith(("P@", "R@", "MRR"))]
    st.dataframe(comp.groupby("system")[metric_cols].mean().round(3), width="stretch")
    abl = pd.read_csv(t.EVAL_DIR / "retrieval_ablation.csv")
    st.markdown("#### Ablation")
    st.dataframe(abl.groupby("variant", sort=False)[["P@3", "R@3", "MRR"]].mean().round(3),
                 width="stretch")
    st.caption("The FlashRank reranker lowers MRR on these 7 questions; the model + warning-code filter recovers "
               "most of it. Small sample; expected sections are a minimum evidence set. See README.")

# ---- About -----------------------------------------------------------------------------------
with tab_about:
    st.image(str(ROOT / "architecture.svg"), width="stretch")
    st.markdown("""
**Tools (read-only, inputs validated):** `search_knowledge`, `analyze_panel_image`, `search_artifacts`,
`get_reference_diagram`, `lookup_site`, `lookup_incidents`.

**Guardrails:** model-first interpretation of codes, photo/register conflict flagged, no bypass / reset /
open-cabinet advice, emergency-first for smoke or fire, no invented live readings, tickets or repairs,
citations checked against tool outputs, bounded execution (8 model calls, 12 tool calls).

**Why replay by default:** the Gemini free tier allows about 20 requests per model per day, so the evaluated
runs are stored and shown here, and live questions are capped.
""")
