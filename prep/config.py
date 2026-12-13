"""Shared paths and model names."""

import os
from pathlib import Path

# transformers 5.x downloads optional hub kernels by default; keep runs offline and reproducible
os.environ.setdefault("USE_HUB_KERNELS", "0")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PDF_PATH = DATA / "raw" / "fema_are_you_ready.pdf"
CHUNKS_DIR = DATA / "chunks"
CHROMA_DIR = DATA / "chroma"
DB_PATH = DATA / "app.db"
ADAPTER_DIR = ROOT / "outputs" / "qwen2.5-1.5b-prep-lora"

SOURCE_NAME = "FEMA P-2064 Are You Ready? (2021)"
# PDF page index (1-based) -> printed page number: content pages 5..34 are printed 1..30
FIRST_CONTENT_PDF_PAGE, LAST_CONTENT_PDF_PAGE, PRINTED_OFFSET = 5, 34, 4

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = "BAAI/bge-reranker-base"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"      # fine-tuned (QLoRA adapter) + query rewriting
ANSWER_MODEL = "Qwen/Qwen2.5-3B-Instruct"     # grounded answers to free questions
RELEVANCE_MIN = 0.05  # reranker probability below which a chunk is treated as irrelevant (corrective step)

CHUNK_STRATEGIES = ("fixed", "section")
DEFAULT_STRATEGY = "section"  # chosen from the chunking experiment (see experiments/)
