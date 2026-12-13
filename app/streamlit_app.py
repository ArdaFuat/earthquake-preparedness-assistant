"""Earthquake Preparedness Assistant – Streamlit UI.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prep import db  # noqa: E402
from prep.config import CHUNK_STRATEGIES, DEFAULT_STRATEGY, SOURCE_NAME  # noqa: E402
from prep.ingest import load_chunks  # noqa: E402

st.set_page_config(page_title="Earthquake Preparedness Assistant", page_icon="🧰", layout="wide")


@st.cache_resource(show_spinner="Loading models (first time only)…")
def pipeline():
    from prep import pipeline as p
    from prep.retrieval import get_retriever
    for s in CHUNK_STRATEGIES:          # warm up retrievers, embedder and reranker
        get_retriever(s).search("emergency kit water", top_n=1)
    from prep import llm
    llm.load("tuned"); llm.load("answer")
    return p


con = db.connect()
households = db.list_households(con)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🧰 Preparedness Assistant")
    st.caption("Earthquake preparedness for households in Turkey")
    hh_labels = {h["label"]: h["id"] for h in households}
    choice = st.selectbox("Household (SQLite)", ["— none —"] + list(hh_labels))
    hid = hh_labels.get(choice)

    st.divider()
    st.subheader("RAG settings")
    strategy = st.radio("Chunking", CHUNK_STRATEGIES, index=CHUNK_STRATEGIES.index(DEFAULT_STRATEGY), horizontal=True,
                        help="fixed = 800-char windows with overlap; section = split at the guide's headings")
    rewrite = st.toggle("Query rewriting + multi-query", True,
                        help="Turkish questions are translated first (opus-mt-tr-en), then rewritten by the LLM")
    hybrid = st.toggle("Hybrid search (BM25 + vectors)", True)
    rerank = st.toggle("Reranking (bge-reranker-base)", True)
    parent = st.toggle("Parent-document context", True)
    corrective = st.toggle("Corrective filter (drop irrelevant chunks)", True)
    prompt = st.radio("Prompt", ["v2_grounded", "v1_basic"], horizontal=True)
    use_api = st.toggle("Live USGS API", True)

    st.divider()
    st.caption(f"PDF: {SOURCE_NAME}\n\nModels: Qwen2.5-1.5B + our QLoRA adapter (checklist), "
               "Qwen2.5-3B (answers), bge-small-en (embeddings), bge-reranker-base")
    st.caption("General preparedness guidance from a public guide. It does not replace AFAD or local "
               "authorities. Households are synthetic demo data; everything runs locally.")

p = pipeline()

tab_plan, tab_ask, tab_data, tab_eval = st.tabs(["📋 My preparedness plan", "💬 Ask the guide", "🗂️ Data sources",
                                                 "📊 Evaluation"])

# ------------------------------------------------------------------ tab 1: checklist
with tab_plan:
    if not hid:
        st.info("Choose a household in the sidebar to build its personalised plan.")
    else:
        prof = db.household_profile(con, hid)
        c1, c2 = st.columns([2, 3])
        with c1:
            st.subheader("Household profile")
            st.write(f"**{prof['province']}** · building {prof['building_year']} · floor {prof['floor']} · "
                     f"target {prof['target_days']} days")
            st.dataframe(pd.DataFrame(prof["members"]).fillna(""), hide_index=True, use_container_width=True)
            if prof["pets"]:
                st.write("Pets: " + ", ".join(prof["pets"]))
        with c2:
            st.subheader("Current kit (SQLite)")
            kit = pd.read_sql("SELECT item, qty, unit, expiry FROM kit_items WHERE household_id=?", con, params=(hid,))
            today = db.today_iso()
            kit["expiry"] = kit["expiry"].fillna("")
            kit["status"] = kit["expiry"].apply(lambda e: "❌ expired" if e and e < today else "✅ ok")
            st.dataframe(kit, hide_index=True, use_container_width=True)

        if st.button("Generate my preparedness plan", type="primary"):
            with st.spinner("Retrieving guide passages and running the fine-tuned model…"):
                st.session_state[f"plan_{hid}"] = p.checklist(hid)
        res = st.session_state.get(f"plan_{hid}")
        if res:
            r = res["result"]
            if r is None:
                st.error("The model output was not valid JSON."); st.code(res["raw"])
            else:
                st.success(r["household_summary"])
                st.progress(min(100, int(r["kit_completeness_pct"])) / 100,
                            text=f"Kit completeness: {r['kit_completeness_pct']}%")
                a, b = st.columns(2)
                with a:
                    st.markdown("#### 🛒 Missing items")
                    st.dataframe(pd.DataFrame(r["missing_items"]), hide_index=True, use_container_width=True)
                with b:
                    st.markdown("#### ⏰ Expired items  \n<small>computed exactly in SQL</small>", unsafe_allow_html=True)
                    if r["expired_items"]:
                        st.dataframe(pd.DataFrame(r["expired_items"]), hide_index=True, use_container_width=True)
                    else:
                        st.write("Nothing expired. 👍")
                    st.markdown("#### ✅ Actions")
                    for act in r["actions"]:
                        st.write(f"- {act['step']}  `p.{act['source_page']}`")

                st.markdown("#### 🌍 Earthquakes around " + prof["province"])
                h, live = res["history"], res["live"]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric(f"M4+ since 2000 (≤{h['radius_km']:.0f} km)", h["total"])
                m2.metric("M5–5.9", h["by_magnitude"]["M5-5.9"])
                m3.metric("M6+", h["by_magnitude"]["M6+"])
                m4.metric("Live: last 365 days (USGS)", live.get("count", 0) if live.get("ok") else "offline")
                if h["strongest"]:
                    st.caption("Strongest recorded (SQLite, USGS catalogue)")
                    st.dataframe(pd.DataFrame(h["strongest"]), hide_index=True, use_container_width=True)
                if live.get("ok") and live["quakes"]:
                    st.caption(f"Recent earthquakes – live from the USGS API ({live['latency_s']} s)")
                    qdf = pd.DataFrame(live["quakes"])
                    st.map(qdf, latitude="lat", longitude="lon", size=20000)
                    st.dataframe(qdf[["time", "magnitude", "place"]], hide_index=True, use_container_width=True)

                with st.expander("How this was produced (evidence)"):
                    st.write(f"Fine-tuned adapter used: **{res['used_adapter']}** · generation "
                             f"{res['timing']['generate_s']} s")
                    st.write("Guide excerpts given to the model:")
                    for e in res["excerpts"]:
                        st.markdown(f"- **p.{e.page}** · {e.section} – {e.text[:220]}…")
                    st.write("Usable inventory sent to the model (expired rows removed by SQL):")
                    st.json(res["inventory"])
                    st.write("Raw model output:")
                    st.code(res["raw"], language="json")

# ------------------------------------------------------------------ tab 2: Q&A
with tab_ask:
    st.caption("Ask in English or Turkish. Answers cite the guide page [p.N], the database [DB] or the live API [USGS]."
               + (" Household data is included." if hid else " Choose a household to include its data."))
    examples = ["What should I do during an earthquake if I am in bed?", "Deprem çantasına ne koymalıyım?",
                "How much water do we need?", "Have there been strong earthquakes near us, and is our kit ready?",
                "What is the capital of France?"]
    ex = st.pills("Examples", examples, selection_mode="single")
    q = st.chat_input("Your question") or ex
    if q:
        cfg = p.AskConfig(strategy=strategy, rewrite=rewrite, hybrid=hybrid, rerank=rerank, parent=parent,
                          corrective=corrective, prompt=prompt, use_api=use_api)
        with st.chat_message("user"):
            st.write(q)
        with st.spinner("Searching the guide…"):
            o = p.ask(q, household_id=hid, cfg=cfg)
        with st.chat_message("assistant"):
            st.markdown(o["answer"])
            t = o["timing"]
            st.caption(f"⏱ total {t['total_s']} s · rewrite {t['rewrite_s']} s · retrieve {t['retrieve_s']} s · "
                       f"rerank {t['rerank_s']} s · generate {t['generate_s']} s")

        with st.expander("1 · Translation + query rewriting", expanded=False):
            st.json({k: o["rewrite"].get(k) for k in ("language", "translation", "rewritten", "variants")})
        with st.expander("2 · Retrieval: before vs after reranking", expanded=True):
            before = pd.DataFrame([{"rank": h.rank_before, "page": h.page, "section": h.section,
                                    "found by": "+".join(h.sources), "fused score": round(h.score, 4),
                                    "text": h.text[:120]} for h in o["retrieval"]["before"]])
            after = pd.DataFrame([{"new rank": i + 1, "was": h.rank_before, "page": h.page, "section": h.section,
                                   "rerank score": None if h.rerank_score is None else round(h.rerank_score, 3),
                                   "text": h.text[:120]} for i, h in enumerate(o["retrieval"]["after"])])
            c1, c2 = st.columns(2)
            c1.markdown("**Before** (hybrid retrieval)"); c1.dataframe(before, hide_index=True)
            c2.markdown("**After** (cross-encoder reranking)"); c2.dataframe(after, hide_index=True)
            if "corrective" in o:
                st.caption(f"Corrective filter: kept {o['corrective']['kept']}, dropped {o['corrective']['dropped']} "
                           f"chunks below relevance {o['corrective']['threshold']}")
        with st.expander("3 · Context given to the model"):
            for b in o["context_blocks"]:
                st.markdown(f"**p.{b['page']}** · {b['section']}"); st.write(b["text"])
            if o.get("db"):
                st.markdown("**[DB]**"); st.json({"history": o["db"]["history"], "expired": o["db"]["expired"]})
            if o.get("api"):
                st.markdown("**[USGS]**"); st.json(o["api"])

# ------------------------------------------------------------------ tab 3: data sources
with tab_data:
    a, b, c = st.columns(3)
    with a:
        st.subheader("📄 PDF")
        st.write(SOURCE_NAME)
        for s in CHUNK_STRATEGIES:
            st.metric(f"{s} chunks", len(load_chunks(s)))
    with b:
        st.subheader("🗄️ SQLite")
        for t in ("provinces", "earthquakes", "households", "members", "kit_items"):
            st.metric(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
    with c:
        st.subheader("🌐 USGS API")
        st.write("earthquake.usgs.gov FDSN event service · no key · cached 5 min")
        st.subheader("🔎 Vector DB")
        st.write("Chroma (persistent), cosine, one collection per chunking strategy")
    st.subheader("Earthquakes per province in the catalogue")
    st.bar_chart(pd.read_sql("SELECT nearest_province AS province, COUNT(*) AS n FROM earthquakes "
                             "WHERE distance_km < 150 GROUP BY 1 ORDER BY 2 DESC", con), x="province", y="n")

# ------------------------------------------------------------------ tab 4: evaluation
with tab_eval:
    res_dir = ROOT / "results"
    st.subheader("Fine-tuning: base vs fine-tuned (50 held-out examples)")
    if (res_dir / "comparison.csv").exists():
        st.dataframe(pd.read_csv(res_dir / "comparison.csv", index_col=0).round(3), use_container_width=True)
    if (res_dir / "loss_curve.png").exists():
        st.image(str(res_dir / "loss_curve.png"), width=600)
    exp = ROOT / "experiments" / "results"
    if exp.exists():
        st.caption("26 evaluation questions (experiments/eval_set.jsonl): English, Turkish, multi-source "
                   "(PDF + SQLite / USGS API) and out-of-scope questions that must be refused.")
        for f in sorted(exp.glob("*.csv")):
            st.subheader(f.stem.replace("_", " ").title())
            df = pd.read_csv(f)
            st.dataframe(df, hide_index=True, use_container_width=True)
            if "mrr@10" in df:
                st.bar_chart(df.set_index(df.columns[0])["mrr@10"], horizontal=True, height=60 + 40 * len(df))
        if (exp / "FINDINGS.md").exists():
            with st.expander("Findings, iterations and failure cases"):
                st.markdown((exp / "FINDINGS.md").read_text(encoding="utf-8"))
    else:
        st.info("Retrieval, RAG and prompt experiments will appear here after running the experiment scripts.")
