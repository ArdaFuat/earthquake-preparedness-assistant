"""Evaluation metrics for the preparedness-checklist generation task.

Used by the fine-tuning notebook (base vs fine-tuned comparison) and by the
application's evaluation scripts. Pure Python, no third-party dependencies.
"""

from __future__ import annotations

import json
import re

REQUIRED_KEYS = {"household_summary", "missing_items", "expired_items", "actions", "kit_completeness_pct"}


def parse_json(text: str) -> dict | None:
    """Parse the first JSON object in a model output; tolerate code fences."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def schema_ok(obj: dict | None) -> bool:
    if not obj or set(obj) != REQUIRED_KEYS:
        return False
    if not all(isinstance(obj[k], list) for k in ("missing_items", "expired_items", "actions")):
        return False
    if not isinstance(obj["kit_completeness_pct"], (int, float)):
        return False
    for k in ("missing_items", "expired_items", "actions"):
        for it in obj[k]:
            if not isinstance(it, dict) or "source_page" not in it:
                return False
    return True


def _items(obj: dict | None, key: str) -> dict[str, dict]:
    if not obj or not isinstance(obj.get(key), list):
        return {}
    out = {}
    for it in obj[key]:
        if isinstance(it, dict) and isinstance(it.get("item"), str):
            out[it["item"].strip().lower()] = it
    return out


def _f1(pred: set, ref: set) -> tuple[float, float, float]:
    if not pred and not ref:
        return 1.0, 1.0, 1.0
    tp = len(pred & ref)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(ref) if ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def context_pages(user_prompt: str) -> set[int]:
    return {int(x) for x in re.findall(r"\[p\.(\d+)\]", user_prompt)}


def score_example(pred_text: str, ref_text: str, user_prompt: str) -> dict:
    """Score one prediction against its reference output."""
    pred = parse_json(pred_text)
    ref = json.loads(ref_text)
    res = {"valid_json": pred is not None, "schema_ok": schema_ok(pred)}

    pm, rm = _items(pred, "missing_items"), _items(ref, "missing_items")
    res["missing_p"], res["missing_r"], res["missing_f1"] = _f1(set(pm), set(rm))
    pe, re_ = _items(pred, "expired_items"), _items(ref, "expired_items")
    res["expired_f1"] = _f1(set(pe), set(re_))[2]
    if pred is None:  # an unparseable output gets no credit, even when the reference lists are empty
        res["missing_p"] = res["missing_r"] = res["missing_f1"] = res["expired_f1"] = 0.0

    # citation checks
    pages = context_pages(user_prompt)
    cited = []
    if pred:
        for k in ("missing_items", "expired_items", "actions"):
            for it in pred.get(k, []) if isinstance(pred.get(k), list) else []:
                if isinstance(it, dict) and "source_page" in it:
                    cited.append(it["source_page"])
    res["citation_in_context"] = (sum(1 for c in cited if c in pages) / len(cited)) if cited else 0.0
    matched = set(pm) & set(rm)
    res["citation_correct"] = (sum(1 for k in matched if pm[k].get("source_page") == rm[k]["source_page"])
                               / len(matched)) if matched else 0.0

    pct = pred.get("kit_completeness_pct") if pred else None
    res["pct_abs_err"] = abs(pct - ref["kit_completeness_pct"]) if isinstance(pct, (int, float)) else 100.0
    return res


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: round(sum(float(r[k]) for r in rows) / len(rows), 4) for k in keys}
