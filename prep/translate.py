"""Turkish -> English translation of user questions before query rewriting.

The guide, embeddings and reranker are English. Small Qwen models mistranslated Turkish
questions in our evaluation (e.g. "mum" = candle became "fire extinguisher" or "lighter"), so a
dedicated MarianMT model (Helsinki-NLP/opus-mt-tr-en, ~300 MB) translates first.
"""

from __future__ import annotations

import re
from functools import lru_cache

MT_MODEL = "Helsinki-NLP/opus-mt-tr-en"
_TR_CHARS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
_TR_WORDS = re.compile(r"\b(mi|mı|mu|mü|miyim|mıyım|ne|neler|nasıl|nerede|neden|hangi|ve|için|bir|var|yok)\b", re.I)


def is_turkish(text: str) -> bool:
    return bool(_TR_CHARS.search(text)) or len(_TR_WORDS.findall(text)) >= 2


@lru_cache(maxsize=1)
def _model():
    from transformers import MarianMTModel, MarianTokenizer
    tok = MarianTokenizer.from_pretrained(MT_MODEL)
    return tok, MarianMTModel.from_pretrained(MT_MODEL).eval()


def to_english(text: str) -> str:
    tok, model = _model()
    out = model.generate(**tok([text], return_tensors="pt", truncation=True), max_new_tokens=128, num_beams=4)
    return tok.decode(out[0], skip_special_tokens=True)
