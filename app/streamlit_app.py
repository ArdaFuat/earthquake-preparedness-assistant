"""Earthquake Preparedness Assistant – Streamlit UI (English / Turkish).

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

from i18n import EXAMPLES, columns, make_t  # noqa: E402
from prep import db  # noqa: E402
from prep.config import CHUNK_STRATEGIES, DEFAULT_STRATEGY, SOURCE_NAME  # noqa: E402
from prep.ingest import load_chunks  # noqa: E402

st.set_page_config(page_title="Earthquake Preparedness Assistant", page_icon="🧰", layout="wide")


@st.cache_resource(show_spinner="Loading models (first time only) / Modeller yükleniyor…")
def pipeline():
    from prep import pipeline as p
    from prep.retrieval import get_retriever
    from prep.translate import to_turkish
    for s in CHUNK_STRATEGIES:          # warm up retrievers, embedder and reranker
        get_retriever(s).search("emergency kit water", top_n=1)
    from prep import llm
    llm.load("tuned"); llm.load("answer")
    to_turkish("Keep water.")           # warm up the English -> Turkish translator
    return p


con = db.connect()
households = db.list_households(con)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    lang_label = st.radio("Dil / Language", ["Türkçe", "English"], horizontal=True)
    LANG = "Turkish" if lang_label == "Türkçe" else "English"
    t = make_t(LANG)

    st.title(t("title"))
    st.caption(t("subtitle"))
    hh_names = {h["id"]: h["label"] for h in households}
    # options are ids, so the chosen household survives a language switch
    hid = st.selectbox(t("household"), [None] + list(hh_names), key="household",
                       format_func=lambda i: t("none") if i is None else hh_names[i])

    st.divider()
    st.subheader(t("rag_settings"))
    strategy = st.radio(t("chunking"), CHUNK_STRATEGIES, index=CHUNK_STRATEGIES.index(DEFAULT_STRATEGY),
                        horizontal=True, help=t("chunking_help"))
    rewrite = st.toggle(t("rewrite"), True, help=t("rewrite_help"))
    hybrid = st.toggle(t("hybrid"), True)
    rerank = st.toggle(t("rerank"), True)
    parent = st.toggle(t("parent"), True)
    corrective = st.toggle(t("corrective"), True)
    prompt = st.radio(t("prompt"), ["v2_grounded", "v1_basic"], horizontal=True)
    use_api = st.toggle(t("api"), True)

    st.divider()
    st.caption(f"PDF: {SOURCE_NAME}\n\n{t('models')}")
    st.caption(t("disclaimer"))
    if LANG == "Turkish":
        st.caption(t("translation_note"))

p = pipeline()

tab_plan, tab_ask, tab_how, tab_data, tab_eval = st.tabs(
    [t("tab_plan"), t("tab_ask"), t("tab_how"), t("tab_data"), t("tab_eval")])


def pretty(answer: str) -> str:
    """Put the 'Sources:' line on its own paragraph (markdown would join it to the last bullet)."""
    return re.sub(r"\n(Sources|Kaynaklar):", r"\n\n\1:", answer)


def table(df: pd.DataFrame, **kw) -> None:
    st.dataframe(columns(df, LANG), hide_index=True, use_container_width=True, **kw)


# ------------------------------------------------------------------ tab 1: checklist
with tab_plan:
    if not hid:
        st.info(t("choose_household"))
    else:
        prof = db.household_profile(con, hid)
        c1, c2 = st.columns([2, 3])
        with c1:
            st.subheader(t("profile"))
            st.write(f"**{prof['province']}** · {t('building')} {prof['building_year']} · {t('floor')} {prof['floor']} · "
                     f"{t('target')} {prof['target_days']} {t('days')}")
            table(pd.DataFrame(prof["members"]).fillna(""))
            if prof["pets"]:
                st.write(f"{t('pets')}: " + ", ".join(prof["pets"]))
        with c2:
            st.subheader(t("kit"))
            kit = pd.read_sql("SELECT item, qty, unit, expiry FROM kit_items WHERE household_id=?", con, params=(hid,))
            today = db.today_iso()
            kit["expiry"] = kit["expiry"].fillna("")
            kit["status"] = kit["expiry"].apply(lambda e: t("expired") if e and e < today else t("ok"))
            if LANG == "Turkish":
                from prep.translate import to_turkish
                kit["item"] = [to_turkish(x) for x in kit["item"]]       # cached per item
            table(kit)

        if st.button(t("generate"), type="primary"):
            with st.spinner(t("generating")):
                st.session_state[f"plan_{hid}_{LANG}"] = p.checklist(hid, language=LANG)
        res = st.session_state.get(f"plan_{hid}_{LANG}")
        if res:
            r = res.get("result_display") or res["result"]
            if r is None:
                st.error(t("invalid_json")); st.code(res["raw"])
            else:
                st.success(r["household_summary"])
                st.progress(min(100, int(r["kit_completeness_pct"])) / 100,
                            text=f"{t('completeness')}: {r['kit_completeness_pct']}%")
                a, b = st.columns(2)
                with a:
                    st.markdown(f"#### {t('missing')}")
                    table(pd.DataFrame(r["missing_items"]))
                with b:
                    st.markdown(f"#### {t('expired_items')}  \n<small>{t('sql_exact')}</small>", unsafe_allow_html=True)
                    if r["expired_items"]:
                        table(pd.DataFrame(r["expired_items"]))
                    else:
                        st.write(t("nothing_expired"))
                    st.markdown(f"#### {t('actions')}")
                    for act in r["actions"]:
                        st.write(f"- {act['step']}  `p.{act['source_page']}`")

                st.markdown(f"#### {t('quakes_around')}{prof['province']}")
                h, live = res["history"], res["live"]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric(t("m4_since", r=f"{h['radius_km']:.0f}"), h["total"])
                m2.metric("M5–5.9", h["by_magnitude"]["M5-5.9"])
                m3.metric("M6+", h["by_magnitude"]["M6+"])
                m4.metric(t("live_365"), live.get("count", 0) if live.get("ok") else t("offline"))
                if h["strongest"]:
                    st.caption(t("strongest"))
                    table(pd.DataFrame(h["strongest"]))
                if live.get("ok") and live["quakes"]:
                    st.caption(t("recent_live", s=live["latency_s"]))
                    qdf = pd.DataFrame(live["quakes"])
                    st.map(qdf, latitude="lat", longitude="lon", size=20000)
                    table(qdf[["time", "magnitude", "place"]])

                with st.expander(t("evidence")):
                    st.write(t("adapter_used", a=res["used_adapter"], s=res["timing"]["generate_s"]))
                    st.write(t("excerpts"))
                    for e in res["excerpts"]:
                        st.markdown(f"- **p.{e.page}** · {e.section} – {e.text[:220]}…")
                    st.write(t("inventory"))
                    st.json(res["inventory"])
                    st.write(t("raw"))
                    st.code(res["raw"], language="json")

# ------------------------------------------------------------------ tab 2: Q&A
with tab_ask:
    st.caption(t("ask_caption") + (t("hh_included") if hid else t("hh_choose")))
    ex = st.pills(t("examples"), EXAMPLES[LANG], selection_mode="single", key=f"ex_{LANG}")
    q = st.chat_input(t("your_question")) or ex
    if q:
        cfg = p.AskConfig(strategy=strategy, rewrite=rewrite, hybrid=hybrid, rerank=rerank, parent=parent,
                          corrective=corrective, prompt=prompt, use_api=use_api)
        with st.chat_message("user"):
            st.write(q)
        with st.spinner(t("searching")):
            o = p.ask(q, household_id=hid, cfg=cfg, language=LANG)
        st.session_state["last_answer"] = o
        with st.chat_message("assistant"):
            st.markdown(pretty(o["answer"]))
            st.caption(t("timing", **o["timing"]))
            if LANG == "Turkish" and o["answer_en"] != o["answer"]:
                with st.popover(t("english_original")):
                    st.markdown(pretty(o["answer_en"]))

        with st.expander(t("step1"), expanded=False):
            st.json({k: o["rewrite"].get(k) for k in ("language", "translation", "rewritten", "variants")})
        with st.expander(t("step2"), expanded=True):
            before = pd.DataFrame([{"rank": h.rank_before, "page": h.page, "section": h.section,
                                    "found by": "+".join(h.sources), "fused score": round(h.score, 4),
                                    "text": h.text[:120]} for h in o["retrieval"]["before"]])
            after = pd.DataFrame([{"new rank": i + 1, "was": h.rank_before, "page": h.page, "section": h.section,
                                   "rerank score": None if h.rerank_score is None else round(h.rerank_score, 3),
                                   "text": h.text[:120]} for i, h in enumerate(o["retrieval"]["after"])])
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(t("before")); table(before)
            with c2:
                st.markdown(t("after")); table(after)
            if "corrective" in o:
                st.caption(t("corrective_caption", **o["corrective"]))
        with st.expander(t("step3")):
            for b in o["context_blocks"]:
                st.markdown(f"**p.{b['page']}** · {b['section']}"); st.write(b["text"])
            if o.get("db"):
                st.markdown("**[DB]**"); st.json({"history": o["db"]["history"], "expired": o["db"]["expired"]})
            if o.get("api"):
                st.markdown("**[USGS]**"); st.json(o["api"])

# ------------------------------------------------------------------ tab 3: how it works
with tab_how:
    from how_it_works import render
    render(LANG, st.session_state.get("last_answer"))

# ------------------------------------------------------------------ tab 4: data sources
with tab_data:
    a, b, c = st.columns(3)
    with a:
        st.subheader(t("pdf"))
        st.write(SOURCE_NAME)
        for s in CHUNK_STRATEGIES:
            st.metric(t("chunks", s=s), len(load_chunks(s)))
    with b:
        st.subheader(t("sqlite"))
        for tb in ("provinces", "earthquakes", "households", "members", "kit_items"):
            st.metric(tb, con.execute(f"SELECT COUNT(*) FROM {tb}").fetchone()[0])
    with c:
        st.subheader(t("usgs"))
        st.write(t("usgs_desc"))
        st.subheader(t("vectordb"))
        st.write(t("chroma_desc"))
    st.subheader(t("per_province"))
    st.bar_chart(pd.read_sql("SELECT nearest_province AS province, COUNT(*) AS n FROM earthquakes "
                             "WHERE distance_km < 150 GROUP BY 1 ORDER BY 2 DESC", con), x="province", y="n")

# ------------------------------------------------------------------ tab 5: evaluation
with tab_eval:
    res_dir = ROOT / "results"
    st.subheader(t("ft_title"))
    if (res_dir / "comparison.csv").exists():
        st.dataframe(pd.read_csv(res_dir / "comparison.csv", index_col=0).round(3), use_container_width=True)
    if (res_dir / "loss_curve.png").exists():
        st.image(str(res_dir / "loss_curve.png"), width=600)
    exp = ROOT / "experiments" / "results"
    if exp.exists():
        st.caption(t("eval_caption"))
        for f in sorted(exp.glob("*.csv")):
            st.subheader(f.stem.replace("_", " ").title())
            df = pd.read_csv(f)
            st.dataframe(df, hide_index=True, use_container_width=True)
            if "mrr@10" in df:
                st.bar_chart(df.set_index(df.columns[0])["mrr@10"], horizontal=True, height=60 + 40 * len(df))
        if (exp / "FINDINGS.md").exists():
            with st.expander(t("findings")):
                st.markdown((exp / "FINDINGS.md").read_text(encoding="utf-8"))
    else:
        st.info(t("no_experiments"))
