"""End-to-end flows used by the Streamlit app and the experiments.

ask()        – question answering: query rewriting -> hybrid retrieval -> reranking ->
               parent-document context -> (+ SQLite facts + live USGS data) -> grounded answer.
checklist()  – personalised preparedness checklist from the fine-tuned model, with the exact
               parts (expired items) computed in SQL.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass

from . import db, llm, prompts, usgs
from .config import DEFAULT_STRATEGY, RELEVANCE_MIN, ROOT
from .retrieval import get_retriever
from .translate import is_turkish, to_english, translate_answer, translate_checklist

sys.path.insert(0, str(ROOT / "scripts"))
from generate_ft_data import SYSTEM_PROMPT as CHECKLIST_SYSTEM  # noqa: E402  (same prompt as in training)


ANSWER_LANGUAGE = "English"
REFUSAL = {"English": "The guide does not cover this. I can only answer earthquake and disaster preparedness questions.",
           "Turkish": "Kılavuzda bu konuda bilgi yok. Yalnızca deprem ve afete hazırlık sorularını yanıtlayabilirim."}


@dataclass
class AskConfig:
    strategy: str = DEFAULT_STRATEGY
    rewrite: bool = True          # advanced RAG 1: query rewriting + multi-query (also translates Turkish)
    hybrid: bool = True           # advanced RAG 2: BM25 + dense with reciprocal rank fusion
    rerank: bool = True
    parent: bool = True           # advanced RAG 3: parent-document retrieval
    corrective: bool = True       # advanced RAG 4: drop chunks the reranker judges irrelevant; refuse if nothing is left
    prompt: str = "v2_grounded"
    top_n: int = 3
    use_db: bool = True
    use_api: bool = True


def rewrite_query(question: str) -> dict:
    """Turkish questions are first machine-translated (MarianMT), then the LLM rewrites the English
    question into a search query plus two variants (multi-query).

    Evaluation run 1 used the 1.5B model on the raw Turkish text: it mistranslated "candles in a power
    outage" as "fire extinguisher in an electrical fire", and the corrective filter then refused a
    valid question. Qwen2.5-3B alone was still wrong ("lighter"), hence the dedicated translator."""
    t0 = time.time()
    turkish = is_turkish(question)
    english = to_english(question) if turkish else question
    msgs = [{"role": "system", "content": prompts.REWRITE_SYSTEM}] + prompts.REWRITE_FEWSHOT + \
           [{"role": "user", "content": english}]
    text, _ = llm.chat(msgs, max_new_tokens=120, model_name="answer")
    obj = llm.parse_json(text) or {}
    rewritten = obj.get("rewritten") if isinstance(obj.get("rewritten"), str) and obj["rewritten"].strip() else english
    variants = [v for v in obj.get("variants", []) if isinstance(v, str) and v.strip()][:2]
    return {"language": "Turkish" if turkish else "English", "translation": english if turkish else None,
            "rewritten": rewritten, "variants": variants + ([english] if turkish else []),
            "raw": text, "seconds": round(time.time() - t0, 2)}


def _db_facts(con, hid: int) -> tuple[str, dict]:
    prof = db.household_profile(con, hid)
    hist = db.quake_history(con, prof["province"])
    expired = db.expired_items(con, hid, db.today_iso())
    strongest = "; ".join(f"M{q['magnitude']} on {q['time'][:10]} ({q['place']})" for q in hist["strongest"][:3])
    # Separate [DB] lines (kit status first) so the answer model notices each fact
    kit = (f"Kit status: EXPIRED items that must be replaced: "
           f"{', '.join(e['item'] + ' (expired ' + e['expiry'] + ')' for e in expired)}."
           if expired else "Kit status: no expired kit items.")
    text = "\n[DB] ".join([
        kit,
        f"Household in {prof['province']}, {len(prof['members'])} people, building from {prof['building_year']}, "
        f"floor {prof['floor']}.",
        f"Earthquake history: since {hist['since'][:4]}, {hist['total']} earthquakes of M4+ occurred within "
        f"{hist['radius_km']} km ({hist['by_magnitude']}); strongest: {strongest}."])
    return text, {"profile": prof, "history": hist, "expired": expired}


def _api_facts(con, province: str) -> tuple[str, dict]:
    lat, lon = con.execute("SELECT lat, lon FROM provinces WHERE name=?", (province,)).fetchone()
    live = usgs.recent_quakes(lat, lon)
    if not live["ok"]:
        return "", live
    if not live["quakes"]:
        return f"No M{live['min_mag']}+ earthquakes within {live['radius_km']} km in the last {live['days']} days.", live
    qs = "; ".join(f"M{q['magnitude']} {q['place']} ({q['time'][:10]})" for q in live["quakes"][:5])
    return (f"{live['count']} M{live['min_mag']}+ earthquakes within {live['radius_km']} km of {province} in the "
            f"last {live['days']} days. Most recent: {qs}."), live


def ask(question: str, household_id: int | None = None, cfg: AskConfig | None = None,
        language: str = "English") -> dict:
    """language: "English" or "Turkish" – the language the user reads. The model always writes the grounded
    answer in English; a Turkish answer is a machine translation of it (see translate.py)."""
    cfg = cfg or AskConfig()
    t0, out = time.time(), {"question": question, "config": vars(cfg)}

    rw = rewrite_query(question) if cfg.rewrite else {"language": "English", "rewritten": question, "variants": []}
    out["rewrite"] = rw
    queries = [rw["rewritten"]] + rw["variants"] + ([question] if cfg.rewrite else [])

    r = get_retriever(cfg.strategy)
    res = r.search(rw["rewritten"], variants=queries, use_bm25=cfg.hybrid, use_rerank=cfg.rerank, top_n=cfg.top_n)
    out["retrieval"] = res
    kept = res["after"]
    if cfg.corrective and cfg.rerank:
        kept = [h for h in res["after"] if (h.rerank_score or 0) >= RELEVANCE_MIN]
        out["corrective"] = {"threshold": RELEVANCE_MIN, "kept": len(kept), "dropped": len(res["after"]) - len(kept)}
    blocks = r.parent_context(kept) if cfg.parent else \
        [{"page": h.page, "section": h.section, "text": h.text} for h in kept]
    out["context_blocks"] = blocks

    db_text = api_text = ""
    if household_id and (cfg.use_db or cfg.use_api):
        con = db.connect()
        db_text, out["db"] = _db_facts(con, household_id)
        if cfg.use_api:
            api_text, out["api"] = _api_facts(con, out["db"]["profile"]["province"])
        if not cfg.use_db:
            db_text = ""
        con.close()

    if not blocks and not db_text and not api_text:
        # nothing relevant was retrieved: refuse instead of letting the model guess
        answer, gen_s = REFUSAL["English"], 0.0
    else:
        # Answers are always written in English: in our tests the 3B model's Turkish answers contained
        # unsafe errors (e.g. "go outside" during shaking, the opposite of the guide). Turkish questions
        # are still understood through query rewriting.
        msgs = prompts.answer_messages(cfg.prompt, question, prompts.context_block(blocks, db_text, api_text),
                                       ANSWER_LANGUAGE)
        answer, gen_s = llm.chat(msgs, max_new_tokens=350, repetition_penalty=1.05, model_name="answer")
    t_tr = time.time()
    answer_en = answer
    if language == "Turkish":
        answer = REFUSAL["Turkish"] if answer == REFUSAL["English"] else translate_answer(answer)
    out.update(answer=answer, answer_en=answer_en, language=language,
               timing={**res["timing"], "rewrite_s": rw.get("seconds", 0), "generate_s": round(gen_s, 2),
                       "translate_s": round(time.time() - t_tr, 2), "total_s": round(time.time() - t0, 2)})
    return out


CHECKLIST_QUERIES = [
    "basic emergency supply kit water food flashlight first aid whistle",
    "other items to add to emergency supply kit medications infant formula pet food blankets",
    "maintain emergency kit check every six months throw out expired canned goods",
    "prepare critical documents waterproof box",
    "earthquake drop cover hold on secure bookshelves professional structural review",
    "family emergency communication plan out-of-state contact",
]


def checklist(household_id: int, language: str = "English") -> dict:
    """Fine-tuned model output + SQL-computed expired items + RAG passages + live API."""
    t0 = time.time()
    con = db.connect()
    today = db.today_iso()
    profile = db.household_profile(con, household_id)
    inventory = db.kit_inventory(con, household_id, today)      # usable stock only
    expired = db.expired_items(con, household_id, today)

    queries = list(CHECKLIST_QUERIES)
    if any(m.get("mobility_limited") for m in profile["members"]):
        queries.append("evacuation meeting places accessible for household members")
    if profile["pets"]:
        queries.append("evacuate with pets pet friendly shelters")
    r = get_retriever("section")
    excerpts, seen = [], set()
    for q in queries:
        for h in r.search(q, use_bm25=True, use_rerank=True, top_n=1)["after"]:
            if h.chunk_id not in seen:
                seen.add(h.chunk_id)
                excerpts.append(h)
    context = "\n".join(f"[p.{h.page}] {h.text.split(': ', 1)[-1]}" for h in excerpts)

    user = (f"Reference date: {today}\n\nHousehold profile:\n{json.dumps(profile, ensure_ascii=False)}\n\n"
            f"Current kit inventory:\n{json.dumps(inventory, ensure_ascii=False)}\n\nGuide excerpts:\n{context}")
    raw, gen_s = llm.chat([{"role": "system", "content": CHECKLIST_SYSTEM}, {"role": "user", "content": user}],
                          max_new_tokens=1280, use_adapter=True)
    result = llm.parse_json(raw)
    if result is not None:
        # exact date logic from SQL replaces the model's weakest field (F1 0.47 in evaluation)
        result["expired_items"] = [{"item": e["item"], "expiry": e["expiry"],
                                    "action": f"discard and replace {e['qty']:g} {e['unit']}", "source_page": 17}
                                   for e in expired]
    lat, lon = con.execute("SELECT lat, lon FROM provinces WHERE name=?", (profile["province"],)).fetchone()
    out = {"profile": profile, "inventory": inventory, "expired_sql": expired, "excerpts": excerpts,
           "history": db.quake_history(con, profile["province"]), "live": usgs.recent_quakes(lat, lon),
           "result": result, "raw": raw,
           "result_display": translate_checklist(result) if result is not None and language == "Turkish" else result, "used_adapter": llm.has_adapter(),
           "timing": {"generate_s": round(gen_s, 2), "total_s": round(time.time() - t0, 2)}}
    con.close()
    return out
