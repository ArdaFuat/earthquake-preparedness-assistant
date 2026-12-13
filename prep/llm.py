"""Generative models.

"tuned"   Qwen2.5-1.5B-Instruct + our QLoRA adapter. The adapter is switched on only for the task it
          was trained for (personalised checklist JSON). With the adapter off, the same weights do
          query rewriting (short JSON, fast).
"answer"  Qwen2.5-3B-Instruct (4-bit) writes grounded answers to free questions. In our tests the
          1.5B model copied context, cited wrong pages and produced broken Turkish, so the larger
          model is used for this open-ended task.

Inference precision: training used QLoRA (4-bit base). A 1.5B model fits in 8 GB as bf16 and
generates several times faster than bitsandbytes 4-bit, so the adapter is applied to the bf16
base. Set PREP_LLM_4BIT=1 to load it in 4-bit on small GPUs.
"""

from __future__ import annotations

import json
import os
import re
import time
from functools import lru_cache

import torch

from .config import ADAPTER_DIR, ANSWER_MODEL, LLM_MODEL

LOAD_4BIT = os.environ.get("PREP_LLM_4BIT") == "1"


def _dtype():
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def _bnb():
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=_dtype(),
                              bnb_4bit_use_double_quant=True)


@lru_cache(maxsize=2)
def load(name: str = "tuned"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if name == "answer":
        tok = AutoTokenizer.from_pretrained(ANSWER_MODEL)
        model = AutoModelForCausalLM.from_pretrained(ANSWER_MODEL, quantization_config=_bnb(), dtype=_dtype(),
                                                     device_map="auto")
    else:
        from peft import PeftModel
        tok = AutoTokenizer.from_pretrained(LLM_MODEL)
        kwargs = dict(dtype=_dtype(), device_map="auto")
        if LOAD_4BIT:
            kwargs["quantization_config"] = _bnb()
        model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, **kwargs)
        if ADAPTER_DIR.exists():
            model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
    model.eval()
    return tok, model


def has_adapter() -> bool:
    return ADAPTER_DIR.exists()


@torch.no_grad()
def chat(messages: list[dict], max_new_tokens: int = 512, use_adapter: bool = False,
         repetition_penalty: float = 1.0, model_name: str = "tuned") -> tuple[str, float]:
    """Greedy generation. Returns (text, seconds)."""
    tok, model = load(model_name)
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(model.device)
    t0 = time.time()
    kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=repetition_penalty,
                  pad_token_id=tok.pad_token_id or tok.eos_token_id)
    if use_adapter or not hasattr(model, "disable_adapter"):
        out = model.generate(**enc, **kwargs)
    else:
        with model.disable_adapter():
            out = model.generate(**enc, **kwargs)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip(), time.time() - t0


def parse_json(text: str):
    """First JSON object in the text; tolerates code fences and trailing junk such as an extra '}'."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start = text.find("{")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        return obj
    except json.JSONDecodeError:
        return None
