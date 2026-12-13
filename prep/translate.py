"""Turkish -> English translation of user questions before query rewriting.

The guide, embeddings and reranker are English. Small Qwen models mistranslated Turkish
questions in our evaluation (e.g. "mum" = candle became "fire extinguisher" or "lighter"), so a
dedicated MarianMT model (Helsinki-NLP/opus-mt-tr-en, ~300 MB) translates first.
"""

from __future__ import annotations

import json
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


# ------------------------------------------------------------------ English -> Turkish (answers, checklist)
# Answers are generated in English and then translated: in our tests Qwen2.5-3B writing Turkish directly
# produced unsafe advice ("go outside" during shaking). A dedicated MT model keeps the meaning of the
# grounded English answer, including negations ("do not run outside" -> "dışarı çıkmayın").
MT_MODEL_TR = "Helsinki-NLP/opus-mt-tc-big-en-tr"
_ANY_TAG = re.compile(r"\[(?:p\.\s*\d+|DB|USGS)\]")
# official Turkish wording (AFAD) for a few phrases the MT model translates literally
_GLOSSARY = [(r"\bYere bırakın\b", "Yere çökün"), (r"\byere bırakın\b", "yere çökün"),
             (r"\bTitreme sırasında\b", "Sarsıntı sırasında"), (r"\btitreme sırasında\b", "sarsıntı sırasında"),
             (r"\btitreme\b", "sarsıntı"), (r"\b[Bb]itmeyen (yiyecek|gıda)", r"bozulmayan \1"), (r"\bRehber\b", "Kılavuz"), (r"\brehber\b", "kılavuz")]


# English phrases the MT model misreads, rewritten before translation
_PRE = [(r"\bsend a text\b", "send a text message"), (r"\bbang on\b", "knock on"),
        (r"\bDrop, Cover,? and Hold On\b", "drop to the ground, take cover and hold on")]
_GLOSSARY += [(r"\b[Tt]itreme\b", lambda m: "Sarsıntı" if m.group(0)[0] == "T" else "sarsıntı"),
              (r"\btuzağa düştüyseniz\b", "enkaz altında kaldıysanız"),
              (r"\btuzağa düşerseniz\b", "enkaz altında kalırsanız"),
              (r"\bTuzağa düştüyseniz\b", "Enkaz altında kaldıysanız"),
              (r"\b(bir )?metin mesajı\b", "kısa mesaj"), (r"\bYere çökün, örtün\b", "Yere çökün, kapanın"),
              (r"\bgüvenli sallanma pozisyonları", "deprem anındaki güvenli pozisyonları"),
              (r"barınakları önceden alın\b", "barınakları önceden belirleyin")]


@lru_cache(maxsize=1)
def _model_tr():
    from transformers import MarianMTModel, MarianTokenizer
    tok = MarianTokenizer.from_pretrained(MT_MODEL_TR)
    return tok, MarianMTModel.from_pretrained(MT_MODEL_TR).eval()


def _fix(text: str) -> str:
    for pat, rep in _GLOSSARY:
        text = re.sub(pat, rep, text)
    return text


@lru_cache(maxsize=2048)
def _tr_one(text: str) -> str:
    return to_turkish_batch([text])[0]


def to_turkish_batch(texts: list[str]) -> list[str]:
    """Translate several English strings at once (batched beam search on the CPU, ~0.4 s per line)."""
    if not texts:
        return []
    tok, model = _model_tr()
    for pat, rep in _PRE:
        texts = [re.sub(pat, rep, t, flags=re.I) for t in texts]
    out = model.generate(**tok(texts, return_tensors="pt", padding=True, truncation=True),
                         max_new_tokens=160, num_beams=4)
    return [_fix(t) for t in tok.batch_decode(out, skip_special_tokens=True)]


def to_turkish(text: str) -> str:
    return _tr_one(text) if text and text.strip() else text


def translate_answer(answer: str) -> str:
    """Translate a cited English answer line by line; citation tags and bullet marks are kept as they are."""
    lines, jobs = answer.splitlines(), []
    out = list(lines)
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if re.match(r"^(Sources?|References?)\s*:", s, re.I):
            out[i] = "Kaynaklar: " + s.split(":", 1)[1].strip()
            continue
        bullet = re.match(r"^\s*([-•*]|\d+\.)\s*", line)
        prefix = bullet.group(0) if bullet else ""
        body = line[len(prefix):]
        tags = " ".join(_ANY_TAG.findall(body))
        text = _ANY_TAG.sub("", body).strip().rstrip(",;").strip()
        jobs.append((i, prefix, text, tags))
    translated = to_turkish_batch([j[2] for j in jobs]) if jobs else []
    for (i, prefix, _, tags), tr in zip(jobs, translated):
        out[i] = f"{prefix}{tr}" + (f" {tags}" if tags else "")
    return "\n".join(out)


def translate_checklist(result: dict) -> dict:
    """Turkish copy of the fine-tuned model's JSON checklist (keys, numbers and pages unchanged)."""
    r = json.loads(json.dumps(result))
    fields = [("household_summary",)] + \
        [("missing_items", i, k) for i in range(len(r.get("missing_items", []))) for k in ("item", "reason", "quantity")] + \
        [("expired_items", i, k) for i in range(len(r.get("expired_items", []))) for k in ("item", "action")] + \
        [("actions", i, "step") for i in range(len(r.get("actions", [])))]

    def get(path):
        v = r
        for p in path:
            v = v[p]
        return v

    paths = [p for p in fields if isinstance(_safe(get, p), str) and _safe(get, p).strip()]
    unique = list(dict.fromkeys(get(p) for p in paths))
    table = dict(zip(unique, checklist_tr(unique)))
    for p in paths:
        parent = r
        for k in p[:-1]:
            parent = parent[k]
        parent[p[-1]] = table[get(p)]
    for item in r.get("missing_items", []):
        if isinstance(item.get("priority"), str):
            item["priority"] = {"high": "yüksek", "medium": "orta", "low": "düşük"}.get(item["priority"], item["priority"])
    return r


def _safe(get, path):
    try:
        return get(path)
    except (KeyError, IndexError, TypeError):
        return None


# ------------------------------------------------------------------ fixed Turkish for the checklist vocabulary
# The fine-tuned model writes items, reasons and actions from a small fixed vocabulary (the templates of
# scripts/generate_ft_data.py). Short imperative fragments are ambiguous for MT ("Secure bookshelves to the
# wall" -> "Duvara güvenli kitap rafları"), so known phrases get a reviewed Turkish wording and only unknown
# text falls back to machine translation.
ITEMS_TR = {
    "N95 masks": "N95 maske", "battery or hand crank radio": "pilli veya kurmalı radyo", "can opener": "konserve açacağı",
    "cash": "nakit para", "change of clothing and sturdy shoes": "yedek kıyafet ve sağlam ayakkabı",
    "copies of important documents": "önemli belgelerin kopyaları", "drinking water": "içme suyu",
    "extra batteries": "yedek pil", "feminine hygiene products": "kadın hijyen ürünleri", "first aid kit": "ilk yardım çantası",
    "flashlight": "el feneri", "games or books for children": "çocuklar için oyun veya kitap",
    "hand sanitizer (60%+ alcohol) and soap": "el dezenfektanı (%60+ alkol) ve sabun",
    "infant formula and diapers": "bebek maması ve bez", "local maps": "yerel haritalar",
    "non-perishable food": "bozulmayan gıda", "pet food and extra water": "evcil hayvan maması ve ek su",
    "prescription medications": "reçeteli ilaçlar", "spare glasses": "yedek gözlük",
    "warm blanket or sleeping bag": "sıcak battaniye veya uyku tulumu", "whistle": "düdük", "wrench or pliers": "anahtar veya pense",
}
UNITS_TR = {"L": "L", "days supply": "günlük", "kit": "adet", "pack": "paket", "pcs": "adet", "person-days": "kişi-gün",
            "pet-days": "hayvan-gün", "reserve": "yedek", "set": "takım", "sets": "takım"}
_PHRASES_TR = [
    (r"(\d+) L \(about one gallon\) per person per day for (\d+) people and (\d+) days",
     r"kişi başı günde \1 L (yaklaşık bir galon), \2 kişi ve \3 gün için"),
    (r"canned and dry food for (\d+) people for (\d+) days", r"\1 kişi için \2 günlük konserve ve kuru gıda"),
    (r"basic kit item", "temel çanta malzemesi"), (r"for the flashlight and radio", "el feneri ve radyo için"),
    (r"to receive official alerts when phones are down", "telefonlar çalışmadığında resmi uyarıları almak için"),
    (r"to signal for help if trapped under debris; one per person",
     "enkaz altında kalınırsa yardım çağırmak için; kişi başı bir tane"),
    (r"protection from dust and smoke; two per person", "toz ve dumana karşı koruma; kişi başı iki tane"),
    (r"to turn off gas and water", "gazı ve suyu kapatmak için"), (r"for canned food", "konserveler için"),
    (r"card payments may not work after a disaster", "afetten sonra kartla ödeme çalışmayabilir"),
    (r"navigation without mobile data", "mobil veri olmadan yol bulmak için"),
    (r"two per person because (.+) has a cold climate", r"kişi başı iki tane, çünkü \1 soğuk bir il"),
    (r"one per person", "kişi başı bir tane"), (r"one set per person", "kişi başı bir takım"),
    (r"hygiene when running water is unavailable", "akan su yokken hijyen için"),
    (r"IDs, deeds, insurance and medical records in a waterproof box",
     "kimlik, tapu, sigorta ve sağlık belgeleri su geçirmez bir kutuda"),
    (r"(\d+)-day supply for (.+)", r"\2 için \1 günlük"), (r"for the infant, (\d+)-day supply", r"bebek için \1 günlük"),
    (r"personal hygiene for female household members", "evdeki kadınlar için kişisel hijyen"),
    (r"to reduce stress for children", "çocukların stresini azaltmak için"),
    (r"for (\d+) pet\(s\) \((.+)\) for (\d+) days", r"\1 evcil hayvan (\2) için \3 gün"),
    (r"current stock is expired", "mevcut stokun süresi geçmiş"),
    (r"you have ([\d.]+), need ([\d.]+)", r"mevcut: \1, gereken: \2"),
    (r"Secure bookshelves, mirrors, TVs and the refrigerator to the wall",
     "Kitaplıkları, aynaları, televizyonları ve buzdolabını duvara sabitleyin"),
    (r"Practi[sc]e Drop, Cover,? and Hold On with every household member",
     "Evdeki herkesle Çök-Kapan-Tutun tatbikatı yapın"),
    (r"Create a family communication plan with an out-of-area contact",
     "Şehir dışından bir irtibat kişisi içeren bir aile iletişim planı hazırlayın"),
    (r"Get a professional structural review: the building was built in (\d+), before current seismic codes",
     r"Binayı bir uzmana inceletin: bina \1 yılında, güncel deprem yönetmeliğinden önce yapılmış"),
    (r"Choose accessible meeting places and plan how (.+) will reach them",
     lambda m: f"Erişilebilir buluşma noktaları seçin ve {m[1].replace(' and ', ' ve ')} için oraya ulaşım planı yapın"),
    (r"Find pet-friendly shelters in advance; public shelters may only accept service animals",
     "Evcil hayvan kabul eden barınakları önceden belirleyin; kamu barınakları yalnızca hizmet hayvanlarını kabul edebilir"),
    (r"Check the kit every six months and rotate food and water",
     "Çantayı altı ayda bir kontrol edin, yiyecek ve suyu tazeleyin"),
    (r"(\d+)-person household in (.+?), floor (-?\d+) of a (\d+) building \(ages ([\d, ]+)\)(, (\d+) pet\(s\))?\. "
     r"Target: (\d+) days of supplies\.",
     lambda m: f"{m[2]}'da {m[1]} kişilik hane, {m[4]} yapımı binanın {m[3]}. katı (yaşlar: {m[5]})"
               + (f", {m[7]} evcil hayvan" if m[7] else "") + f". Hedef: {m[8]} günlük erzak."),
    (r"for ([A-ZÇĞİÖŞÜ][\w]+(?:(?:, | and )[A-ZÇĞİÖŞÜ][\w]+)*)", lambda m: m[1].replace(" and ", " ve ") + " için"),
]


def _known_tr(text: str) -> str | None:
    """Reviewed Turkish for a known checklist phrase; parts joined by '; ' are handled one by one."""
    t = text.strip().rstrip(".") if not text.strip().endswith("supplies.") else text.strip()
    if t in ITEMS_TR:
        return ITEMS_TR[t]
    m = re.fullmatch(r"([\d.]+) (.+)", t)                     # quantities such as "28 L", "7 days supply"
    if m and m[2] in UNITS_TR:
        return f"{m[1]} {UNITS_TR[m[2]]}"
    m = re.fullmatch(r"discard and replace ([\d.]+) (.+)", t)  # expired-item action written by the pipeline
    if m:
        return f"atın ve yenisini alın ({m[1]} {UNITS_TR.get(m[2], m[2])})"
    for pat, rep in _PHRASES_TR:
        if re.fullmatch(pat, t):
            return re.sub(pat, rep, t)
    parts = t.split("; ")
    for i in range(len(parts) - 1, 0, -1):                     # e.g. "<reason with ;>; you have 1, need 2"
        head, tail = _known_tr("; ".join(parts[:i])), _known_tr("; ".join(parts[i:]))
        if head and tail:
            return f"{head}; {tail}"
    return None


def checklist_tr(texts: list[str]) -> list[str]:
    """Known phrases from the reviewed table, the rest by machine translation."""
    known = [_known_tr(x) for x in texts]
    unknown = [x for x, k in zip(texts, known) if k is None]
    mt = iter(to_turkish_batch(unknown)) if unknown else iter(())
    return [k if k is not None else next(mt) for k in known]
