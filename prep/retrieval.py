"""Semantic retrieval: embeddings + Chroma, BM25 keyword search, hybrid fusion, reranking and
parent-document expansion.

Pipeline for one query:
    dense top-k (Chroma, bge-small)  ─┐
                                      ├─ Reciprocal Rank Fusion ─> cross-encoder rerank ─> top-n
    BM25 top-k (keyword)             ─┘                                 (bge-reranker-base)
Then, for section chunks, each hit can be expanded to its whole parent section for the LLM.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from functools import lru_cache

import chromadb
from rank_bm25 import BM25Okapi

from .config import CHROMA_DIR, CHUNK_STRATEGIES, EMBED_MODEL, EMBED_QUERY_PREFIX, RERANK_MODEL
from .ingest import load_chunks, load_sections

RRF_K = 60


@dataclass
class Hit:
    chunk_id: str
    text: str
    page: int
    section: str
    parent_id: str
    score: float
    rank_before: int = 0          # rank before reranking (1-based), for the before/after view
    rerank_score: float | None = None
    sources: list[str] = field(default_factory=list)   # which retrievers found it: dense, bm25


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    import torch
    return SentenceTransformer(EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    import torch
    return CrossEncoder(RERANK_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def chroma():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def build_index() -> dict:
    """Embed every chunk of both strategies and store them in Chroma (one collection each)."""
    client, model, sizes = chroma(), embedder(), {}
    for strategy in CHUNK_STRATEGIES:
        chunks = load_chunks(strategy)
        name = f"fema_{strategy}"
        if name in [c.name for c in client.list_collections()]:
            client.delete_collection(name)
        col = client.create_collection(name, metadata={"hnsw:space": "cosine", "embed_model": EMBED_MODEL})
        vecs = model.encode([c["text"] for c in chunks], normalize_embeddings=True, batch_size=32)
        col.add(ids=[c["chunk_id"] for c in chunks], documents=[c["text"] for c in chunks],
                embeddings=vecs.tolist(),
                metadatas=[{"page": c["page"], "page_end": c["page_end"], "section": c["section"],
                            "parent_id": c["parent_id"], "strategy": strategy, "source": c["source"]}
                           for c in chunks])
        sizes[strategy] = col.count()
    return sizes


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self, strategy: str):
        self.strategy = strategy
        self.chunks = {c["chunk_id"]: c for c in load_chunks(strategy)}
        self.ids = list(self.chunks)
        self.bm25 = BM25Okapi([_tokenize(self.chunks[i]["text"]) for i in self.ids])
        self.col = chroma().get_collection(f"fema_{strategy}")
        self.sections = load_sections() if strategy == "section" else {}

    def _hit(self, cid: str, score: float) -> Hit:
        c = self.chunks[cid]
        return Hit(cid, c["text"], c["page"], c["section"], c["parent_id"], score)

    def dense(self, query: str, k: int = 20) -> list[Hit]:
        q = embedder().encode([EMBED_QUERY_PREFIX + query], normalize_embeddings=True)[0]
        res = self.col.query(query_embeddings=[q.tolist()], n_results=k)
        return [self._hit(cid, 1 - d) for cid, d in zip(res["ids"][0], res["distances"][0])]

    def keyword(self, query: str, k: int = 20) -> list[Hit]:
        scores = self.bm25.get_scores(_tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [self._hit(self.ids[i], float(scores[i])) for i in top if scores[i] > 0]

    def hybrid(self, queries: list[str], k: int = 20, use_bm25: bool = True) -> list[Hit]:
        """Reciprocal Rank Fusion over dense (and BM25) results of one or more query variants."""
        fused: dict[str, float] = {}
        found: dict[str, set] = {}
        for q in queries:
            lists = [("dense", self.dense(q, k))] + ([("bm25", self.keyword(q, k))] if use_bm25 else [])
            for name, hits in lists:
                for rank, h in enumerate(hits):
                    fused[h.chunk_id] = fused.get(h.chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
                    found.setdefault(h.chunk_id, set()).add(name)
        order = sorted(fused, key=lambda cid: -fused[cid])[:k]
        out = []
        for r, cid in enumerate(order, 1):
            h = self._hit(cid, fused[cid]); h.rank_before = r; h.sources = sorted(found[cid])
            out.append(h)
        return out

    def rerank(self, query: str | list[str], hits: list[Hit], top_n: int = 5) -> list[Hit]:
        """Cross-encoder relevance. With several query variants a chunk gets its best score, so one
        unlucky wording (e.g. "blackout" vs "power outage") cannot sink a relevant chunk."""
        if not hits:
            return []
        queries = [q for q in dict.fromkeys([query] if isinstance(query, str) else query) if q and q.strip()]
        scores = reranker().predict([(q, h.text) for q in queries for h in hits])
        for i, h in enumerate(hits):
            h.rerank_score = float(max(scores[j * len(hits) + i] for j in range(len(queries))))
        return sorted(hits, key=lambda h: -h.rerank_score)[:top_n]

    def parent_context(self, hits: list[Hit], window: int = 1) -> list[dict]:
        """Parent-document retrieval: widen each small hit with its neighbouring chunks from the same
        section (window on each side). Neighbours on the same page are merged into one block, so every
        block keeps an exact page number for citations. Deduplicated across hits."""
        if self.strategy != "section":
            return [{"page": h.page, "section": h.section, "text": h.text} for h in hits]
        by_parent: dict[str, list[str]] = {}
        for cid, c in self.chunks.items():
            by_parent.setdefault(c["parent_id"], []).append(cid)
        blocks, used = [], set()
        for h in hits:
            sibs = by_parent.get(h.parent_id, [h.chunk_id])
            i = sibs.index(h.chunk_id)
            ids = [c for c in sibs[max(0, i - window): i + window + 1] if c not in used]
            used.update(ids)
            for cid in ids:
                c = self.chunks[cid]
                body = c["text"].split(": ", 1)[-1]   # drop the repeated heading prefix
                if blocks and blocks[-1]["page"] == c["page"] and blocks[-1]["parent"] == c["parent_id"]:
                    blocks[-1]["text"] += " " + body
                else:
                    blocks.append({"page": c["page"], "section": c["section"], "parent": c["parent_id"], "text": body})
        return blocks

    def search(self, query: str, variants: list[str] | None = None, use_bm25: bool = True,
               use_rerank: bool = True, k: int = 20, top_n: int = 5) -> dict:
        """Full retrieval. Returns hits before and after reranking plus timings."""
        t0 = time.time()
        before = self.hybrid(variants or [query], k=k, use_bm25=use_bm25)
        t1 = time.time()
        after = self.rerank([query] + (variants or []), [Hit(**vars(h)) for h in before], top_n) \
            if use_rerank else before[:top_n]
        return {"before": before[:max(top_n, 10)], "after": after,
                "timing": {"retrieve_s": round(t1 - t0, 3), "rerank_s": round(time.time() - t1, 3)}}


@lru_cache(maxsize=2)
def get_retriever(strategy: str) -> Retriever:
    return Retriever(strategy)
