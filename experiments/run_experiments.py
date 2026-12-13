"""Evaluation experiments on the 26-question evaluation set (experiments/eval_set.jsonl).

Retrieval stage (no answer generation):
  1. chunking      – fixed vs section chunks, dense retrieval only
  2. reranking     – the same candidate list before and after the cross-encoder
  3. advanced_rag  – ablation: dense baseline -> +hybrid -> +query rewriting -> both -> +reranking
Answer stage (end-to-end generation):
  4. prompts       – v1_basic vs v2_grounded with the full retrieval pipeline
  5. end_to_end    – baseline RAG vs full system (both with v2), incl. DB/API questions and refusals

A retrieved chunk counts as relevant when it lies on one of the question's gold pages AND contains
one of its answer keywords (keywords and pages were checked against the PDF text).

Usage:  python experiments/run_experiments.py [retrieval|answers|all]
Outputs: experiments/results/*.csv (summary tables) and experiments/results/details/*.jsonl
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prep.pipeline import AskConfig, ask, rewrite_query  # noqa: E402
from prep.retrieval import get_retriever  # noqa: E402

OUT = ROOT / "experiments" / "results"
DETAILS = OUT / "details"
QUESTIONS = [json.loads(l) for l in open(ROOT / "experiments" / "eval_set.jsonl", encoding="utf-8")]
RETRIEVAL_QS = [q for q in QUESTIONS if q["gold_pages"]]
K = 10


# ------------------------------------------------------------------ helpers
def is_relevant(q: dict, chunk: dict) -> bool:
    pages = set(range(chunk["page"], chunk.get("page_end", chunk["page"]) + 1))
    if not pages & set(q["gold_pages"]):
        return False
    kws = [k.lower() for k in q["keywords"] if not k.startswith("[")]
    return not kws or any(k in chunk["text"].lower() for k in kws)


def rank_metrics(q: dict, ranked_ids: list[str], chunks: dict) -> dict:
    rel = [is_relevant(q, chunks[c]) for c in ranked_ids[:K]]
    first = next((i + 1 for i, r in enumerate(rel) if r), None)
    return {"hit@1": float(any(rel[:1])), "hit@3": float(any(rel[:3])), "hit@5": float(any(rel[:5])),
            "p@3": sum(rel[:3]) / 3, "mrr@10": 1 / first if first else 0.0}


def summarize(rows: list[dict], by: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metrics = [c for c in df.columns if c not in ("id", "lang", "difficulty", by)]
    out = []
    for name, g in df.groupby(by, sort=False):
        row = {by: name, "n": len(g)}
        row.update({m: round(g[m].mean(), 3) for m in metrics})
        for lang in ("en", "tr"):
            sub = g[g["lang"] == lang]
            if len(sub) and "mrr@10" in g:
                row[f"mrr@10 ({lang})"] = round(sub["mrr@10"].mean(), 3)
        out.append(row)
    return pd.DataFrame(out)


def save(df: pd.DataFrame, name: str, rows: list[dict] | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True); DETAILS.mkdir(exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    if rows is not None:
        with open(DETAILS / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"\n== {name} ==\n{df.to_string(index=False)}")


# ------------------------------------------------------------------ retrieval experiments
def retrieval_experiments() -> None:
    rewrites = {}
    for q in RETRIEVAL_QS:
        rw = rewrite_query(q["question"])
        rewrites[q["id"]] = [rw["rewritten"]] + rw["variants"] + [q["question"]]
    with open(DETAILS / "rewrites.json", "w", encoding="utf-8") as f:
        json.dump(rewrites, f, ensure_ascii=False, indent=1)

    # 1. chunking: dense only, original question
    rows = []
    for strategy in ("fixed", "section"):
        r = get_retriever(strategy)
        for q in RETRIEVAL_QS:
            ids = [h.chunk_id for h in r.dense(q["question"], K)]
            rows.append({"strategy": strategy, "id": q["id"], "lang": q["lang"], "difficulty": q["difficulty"],
                         **rank_metrics(q, ids, r.chunks)})
    save(summarize(rows, "strategy"), "1_chunking", rows)

    # 2. reranking: same candidates (hybrid + rewriting, top 20) before vs after cross-encoder
    r = get_retriever("section")
    rows = []
    for q in RETRIEVAL_QS:
        res = r.search(rewrites[q["id"]][0], variants=rewrites[q["id"]], use_bm25=True, use_rerank=True, k=20, top_n=K)
        before = [h.chunk_id for h in r.hybrid(rewrites[q["id"]], k=20)]
        after = [h.chunk_id for h in res["after"]]
        base = {"id": q["id"], "lang": q["lang"], "difficulty": q["difficulty"]}
        rows.append({"stage": "before rerank (hybrid RRF)", **base, **rank_metrics(q, before, r.chunks)})
        rows.append({"stage": "after rerank (bge-reranker-base)", **base, **rank_metrics(q, after, r.chunks),
                     "rerank_s": res["timing"]["rerank_s"]})
    save(summarize(rows, "stage"), "2_reranking", rows)

    # 3. advanced RAG ablation (section chunks)
    variants = {
        "A dense only (baseline)": dict(rewrite=False, hybrid=False, rerank=False),
        "B + hybrid BM25": dict(rewrite=False, hybrid=True, rerank=False),
        "C + query rewriting": dict(rewrite=True, hybrid=False, rerank=False),
        "D + rewriting + hybrid": dict(rewrite=True, hybrid=True, rerank=False),
        "E + rewriting + hybrid + rerank (final)": dict(rewrite=True, hybrid=True, rerank=True),
    }
    rows = []
    for name, v in variants.items():
        for q in RETRIEVAL_QS:
            queries = rewrites[q["id"]] if v["rewrite"] else [q["question"]]
            t0 = time.time()
            res = r.search(queries[0], variants=queries, use_bm25=v["hybrid"], use_rerank=v["rerank"], k=20, top_n=K)
            ids = [h.chunk_id for h in res["after"]]
            rows.append({"config": name, "id": q["id"], "lang": q["lang"], "difficulty": q["difficulty"],
                         **rank_metrics(q, ids, r.chunks), "latency_s": round(time.time() - t0, 3)})
    save(summarize(rows, "config"), "3_advanced_rag", rows)


# ------------------------------------------------------------------ answer experiments
REFUSAL_RE = re.compile(r"does not cover|not covered|cannot answer|can only answer", re.I)


def score_answer(q: dict, o: dict) -> dict:
    a = o["answer"]
    ctx_pages = {b["page"] for b in o["context_blocks"]}
    cited = [int(p) for p in re.findall(r"\[p\.\s*(\d+)\]", a)]
    refused = bool(REFUSAL_RE.search(a))
    kws = q["keywords"]
    lines = [l for l in a.splitlines() if l.strip().startswith(("-", "•", "*")) or re.match(r"^\d+\.", l.strip())]
    row = {
        # was a gold page given to the model at all? (keyword recall alone misses wrong-topic answers)
        "gold_page_in_context": float(bool(ctx_pages & set(q["gold_pages"]))) if q["gold_pages"] else None,
        "keyword_recall": (sum(k.lower() in a.lower() for k in kws) / len(kws)) if kws else None,
        "has_citation": float(bool(re.search(r"\[(p\.\s*\d+|DB|USGS)\]", a))),
        "cited_bullets": (sum(bool(re.search(r"\[(p\.\s*\d+|DB|USGS)\]", l)) for l in lines) / len(lines)) if lines else None,
        "citation_page_precision": (sum(p in q["gold_pages"] for p in cited) / len(cited))
        if cited and q["gold_pages"] else None,
        "refusal_correct": float(refused == bool(q.get("expect_refusal"))),
        "uses_db": float("[DB]" in a) if "db" in q["sources"] else None,
        "uses_api": float("[USGS]" in a) if "api" in q["sources"] else None,
        "words": len(a.split()),
        "latency_s": o["timing"]["total_s"],
    }
    return row


def run_answers(configs: dict[str, AskConfig], name: str) -> None:
    rows = []
    for cname, cfg in configs.items():
        for q in QUESTIONS:
            o = ask(q["question"], household_id=q.get("household_id"), cfg=cfg)
            s = score_answer(q, o)
            rows.append({"config": cname, "id": q["id"], "lang": q["lang"], "difficulty": q["difficulty"], **s,
                         "answer": o["answer"], "question": q["question"],
                         "context_pages": [b["page"] for b in o["context_blocks"]]})
            print(cname, q["id"], s["keyword_recall"], s["refusal_correct"], round(s["latency_s"], 1), flush=True)
    df = pd.DataFrame(rows)
    metric_cols = ["gold_page_in_context", "keyword_recall", "has_citation", "cited_bullets", "citation_page_precision", "refusal_correct",
                   "uses_db", "uses_api", "words", "latency_s"]
    summary = df.groupby("config", sort=False)[metric_cols].mean(numeric_only=True).round(3).reset_index()
    summary.insert(1, "n", df.groupby("config", sort=False).size().values)
    save(summary, name, rows)


def answer_experiments() -> None:
    full = dict(rewrite=True, hybrid=True, rerank=True, parent=True, corrective=True)
    base = dict(rewrite=False, hybrid=False, rerank=False, parent=False, corrective=False)
    run_answers({"v1_basic (full retrieval)": AskConfig(prompt="v1_basic", **full),
                 "v2_grounded (full retrieval)": AskConfig(prompt="v2_grounded", **full)}, "4_prompts")
    run_answers({"baseline RAG (dense, no rewrite/rerank/filter) + v2": AskConfig(prompt="v2_grounded", **base),
                 "final system (all techniques) + v2": AskConfig(prompt="v2_grounded", **full)}, "5_end_to_end")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    DETAILS.mkdir(parents=True, exist_ok=True)
    if stage in ("retrieval", "all"):
        retrieval_experiments()
    if stage in ("answers", "all"):
        answer_experiments()
