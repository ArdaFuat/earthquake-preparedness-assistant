"""Generate a synthetic, reproducible fine-tuning dataset for the Earthquake
Preparedness Assistant.

Task: given a household profile, its current emergency-kit inventory and
retrieved guide excerpts, produce a personalised preparedness checklist as a
strict JSON object that cites guide pages.

The target outputs are computed by deterministic rules taken from FEMA
"Are You Ready?" (P-2064, 2021). Page numbers are the printed page numbers of
that guide. Household profiles are fully synthetic: no real personal data.

Usage:
    python scripts/generate_ft_data.py --seed 42 --train 400 --val 50 --test 50
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "finetune"
REFERENCE_DATE = date(2026, 12, 1)  # fixed "today" so the dataset is reproducible
LITERS_PER_PERSON_DAY = 4  # FEMA: one gallon (~3.8 L) per person per day, p.16

# ---------------------------------------------------------------------------
# Guide excerpts (verbatim or near-verbatim from FEMA P-2064, public domain)
# ---------------------------------------------------------------------------
PASSAGES = {
    "kit_basic": (16, "Your basic emergency supply kit should include the following: Water. Keep one gallon "
                      "of drinking water, per person, per day in your kit. Depending on where you live, you may "
                      "wish to keep 3, 7, or even 14 days of water on hand. Food. Keep as much non-perishable "
                      "food, like cans and dry goods, as your family will need to survive a major disaster. Cash. "
                      "Battery-powered or hand crank radio. Flashlight and extra batteries. First aid kit. Whistle. "
                      "N95 respirator masks. Wrench or pliers to turn off utilities. Can opener. Local maps."),
    "kit_extra": (17, "Other items you may want to add to your emergency supply kit: Prescription medications "
                      "and glasses. Infant formula and diapers. Pet food and extra water for your pet. Important "
                      "family documents. Sleeping bag or warm blanket for each person; you may need extra bedding "
                      "if you live in a cold climate. Complete change of clothing. Fire extinguisher. Personal "
                      "feminine hygiene products. Books, games, puzzles, or other activities for children. "
                      "Cleaning supplies, soap, and hand sanitizer that has at least 60 percent alcohol. Consider "
                      "additional factors such as ages, diets, health, mobility, and the local climate."),
    "kit_maintain": (17, "After putting together your emergency supply kits, check your needs every six months. "
                         "Keep canned foods in a dry, cool place. Throw out any canned good that is expired or has "
                         "become swollen, dented, or corroded. Use foods before they go bad and replace them with "
                         "fresh supplies. Store commercially bottled water with your kit, not tap water."),
    "documents": (18, "Collect household identification documents, financial and legal documents, medical "
                      "information and proof of insurance. Keep paper copies in a fire- and waterproof box or safe "
                      "and keep electronic copies in a password protected, encrypted format."),
    "earthquake": (6, "Earthquake: Drop, Cover, and Hold On. Secure household and workplace items and appliances "
                      "(bookshelves, light fixtures, mirrors, televisions, computers, refrigerators) to protect "
                      "against falling debris. Strengthen home and workplace structures based on a professional "
                      "review. Do not run outside. If in bed, stay there and cover your head and neck with a pillow."),
    "comm_plan": (14, "Create a Family Emergency Communication Plan. Collect contact information for your family "
                      "and set an out-of-state point of contact. Practice your plan once you have developed it."),
    "evacuation": (15, "Pick safe meeting places in several different directions. Make sure these locations are "
                       "accessible for household members and create a plan on how they will get there."),
    "pets_evac": (16, "Take your pets with you but understand that only service animals may be allowed in public "
                      "shelters. Research pet friendly shelters or places to board your pets before a disaster."),
    # distractors: relevant to the guide, not to this task
    "wildfire": (13, "Wildfire: Set up defense zones around your home and property. Use fire-resistant materials."),
    "flood_ins": (21, "Do You Need Flood Insurance? Flooding is the most common and costly disaster."),
    "volunteer": (24, "Take Part in Your Community. Volunteer, train in CPR and first aid, or donate cash to a "
                      "recognized disaster relief organization."),
}
DISTRACTORS = ["wildfire", "flood_ins", "volunteer"]

# province -> cold climate flag (affects bedding advice)
PROVINCES = {
    "Istanbul": False, "Izmir": False, "Ankara": True, "Bursa": False, "Kocaeli": False,
    "Hatay": False, "Kahramanmaras": False, "Malatya": True, "Erzurum": True, "Van": True,
    "Duzce": False, "Bingol": True, "Denizli": False, "Antalya": False, "Sakarya": False,
}

MALE_NAMES = ["Ahmet", "Mehmet", "Can", "Emre", "Murat", "Ali", "Kerem", "Burak", "Hasan", "Yusuf"]
FEMALE_NAMES = ["Ayse", "Elif", "Zeynep", "Fatma", "Selin", "Merve", "Hatice", "Ece", "Deniz", "Esra"]

SYSTEM_PROMPT = (
    "You are an earthquake preparedness assistant. Using ONLY the household profile, the kit inventory and the "
    "guide excerpts provided, return a personalised preparedness checklist as a single JSON object with the keys: "
    "household_summary, missing_items, expired_items, actions, kit_completeness_pct. Every missing item, expired "
    "item and action must cite the guide page it comes from in source_page. Do not invent items or pages that are "
    "not supported by the excerpts. Output JSON only."
)


# ---------------------------------------------------------------------------
# Profile and inventory sampling
# ---------------------------------------------------------------------------
def sample_member(rng: random.Random, role: str) -> dict:
    if role == "adult":
        age = rng.randint(22, 64)
    elif role == "elderly":
        age = rng.randint(65, 90)
    elif role == "child":
        age = rng.randint(2, 15)
    else:  # infant
        age = 0
    sex = rng.choice(["F", "M"])
    name = rng.choice(FEMALE_NAMES if sex == "F" else MALE_NAMES)
    member = {"name": name, "age": age, "sex": sex}
    if age >= 40 and rng.random() < (0.6 if age >= 65 else 0.25):
        member["prescription_meds"] = True
    if age >= 10 and rng.random() < 0.3:
        member["wears_glasses"] = True
    if age >= 65 and rng.random() < 0.4:
        member["mobility_limited"] = True
    return member


def sample_profile(rng: random.Random) -> dict:
    roles = ["adult"] * rng.randint(1, 2)
    roles += ["child"] * rng.choice([0, 0, 1, 2])
    if rng.random() < 0.15:
        roles.append("infant")
    if rng.random() < 0.3:
        roles += ["elderly"] * rng.randint(1, 2)
    members = [sample_member(rng, r) for r in roles]
    pets = []
    if rng.random() < 0.35:
        pets = [rng.choice(["cat", "dog"]) for _ in range(rng.randint(1, 2))]
    province = rng.choice(list(PROVINCES))
    return {
        "province": province,
        "building_year": rng.randint(1965, 2023),
        "floor": rng.randint(0, 12),
        "target_days": rng.choice([3, 3, 7, 7, 14]),
        "members": members,
        "pets": pets,
    }


def required_items(p: dict) -> list[dict]:
    """Return required kit items with quantity, priority and source page."""
    n = len(p["members"])
    days = p["target_days"]
    cold = PROVINCES[p["province"]]
    req = [
        {"item": "drinking water", "qty": LITERS_PER_PERSON_DAY * n * days, "unit": "L", "priority": "high", "page": 16,
         "reason": f"{LITERS_PER_PERSON_DAY} L (about one gallon) per person per day for {n} people and {days} days"},
        {"item": "non-perishable food", "qty": n * days, "unit": "person-days", "priority": "high", "page": 16,
         "reason": f"canned and dry food for {n} people for {days} days"},
        {"item": "first aid kit", "qty": 1, "unit": "kit", "priority": "high", "page": 16, "reason": "basic kit item"},
        {"item": "flashlight", "qty": 1, "unit": "pcs", "priority": "high", "page": 16, "reason": "basic kit item"},
        {"item": "extra batteries", "qty": 1, "unit": "set", "priority": "medium", "page": 16,
         "reason": "for the flashlight and radio"},
        {"item": "battery or hand crank radio", "qty": 1, "unit": "pcs", "priority": "medium", "page": 16,
         "reason": "to receive official alerts when phones are down"},
        {"item": "whistle", "qty": n, "unit": "pcs", "priority": "high", "page": 16,
         "reason": "to signal for help if trapped under debris; one per person"},
        {"item": "N95 masks", "qty": 2 * n, "unit": "pcs", "priority": "medium", "page": 16,
         "reason": "protection from dust and smoke; two per person"},
        {"item": "wrench or pliers", "qty": 1, "unit": "pcs", "priority": "medium", "page": 16,
         "reason": "to turn off gas and water"},
        {"item": "can opener", "qty": 1, "unit": "pcs", "priority": "low", "page": 16, "reason": "for canned food"},
        {"item": "cash", "qty": 1, "unit": "reserve", "priority": "medium", "page": 16,
         "reason": "card payments may not work after a disaster"},
        {"item": "local maps", "qty": 1, "unit": "pcs", "priority": "low", "page": 16,
         "reason": "navigation without mobile data"},
        {"item": "warm blanket or sleeping bag", "qty": n * (2 if cold else 1), "unit": "pcs", "priority": "medium",
         "page": 17, "reason": ("two per person because " + p["province"] + " has a cold climate") if cold
         else "one per person"},
        {"item": "change of clothing and sturdy shoes", "qty": n, "unit": "sets", "priority": "low", "page": 17,
         "reason": "one set per person"},
        {"item": "hand sanitizer (60%+ alcohol) and soap", "qty": 1, "unit": "set", "priority": "low", "page": 17,
         "reason": "hygiene when running water is unavailable"},
        {"item": "copies of important documents", "qty": 1, "unit": "set", "priority": "medium", "page": 18,
         "reason": "IDs, deeds, insurance and medical records in a waterproof box"},
    ]
    meds = [m["name"] for m in p["members"] if m.get("prescription_meds")]
    if meds:
        req.append({"item": "prescription medications", "qty": days, "unit": "days supply", "priority": "high",
                    "page": 17, "reason": f"{days}-day supply for {', '.join(sorted(set(meds)))}"})
    glasses = [m["name"] for m in p["members"] if m.get("wears_glasses")]
    if glasses:
        req.append({"item": "spare glasses", "qty": len(glasses), "unit": "pcs", "priority": "medium", "page": 17,
                    "reason": f"for {', '.join(glasses)}"})
    infants = [m for m in p["members"] if m["age"] < 2]
    if infants:
        req.append({"item": "infant formula and diapers", "qty": days, "unit": "days supply", "priority": "high",
                    "page": 17, "reason": f"for the infant, {days}-day supply"})
    if any(m["sex"] == "F" and 12 <= m["age"] <= 55 for m in p["members"]):
        req.append({"item": "feminine hygiene products", "qty": 1, "unit": "pack", "priority": "low", "page": 17,
                    "reason": "personal hygiene for female household members"})
    if any(2 <= m["age"] <= 15 for m in p["members"]):
        req.append({"item": "games or books for children", "qty": 1, "unit": "set", "priority": "low", "page": 17,
                    "reason": "to reduce stress for children"})
    if p["pets"]:
        k = len(p["pets"])
        req.append({"item": "pet food and extra water", "qty": k * days, "unit": "pet-days", "priority": "medium",
                    "page": 17, "reason": f"for {k} pet(s) ({', '.join(p['pets'])}) for {days} days"})
    return req


def sample_inventory(rng: random.Random, req: list[dict]) -> list[dict]:
    inv = []
    for r in req:
        roll = rng.random()
        if roll < 0.35:
            continue  # item absent
        qty = r["qty"] if roll > 0.65 else max(1, int(r["qty"] * rng.uniform(0.2, 0.9)))
        qty = min(qty, r["qty"])
        entry = {"item": r["item"], "qty": qty, "unit": r["unit"]}
        if r["item"] in {"drinking water", "non-perishable food", "prescription medications",
                         "infant formula and diapers", "pet food and extra water", "extra batteries"}:
            # expiry from 18 months ago to 24 months ahead
            entry["expiry"] = (REFERENCE_DATE + timedelta(days=rng.randint(-540, 720))).isoformat()
        inv.append(entry)
    # occasional irrelevant item
    if rng.random() < 0.3:
        inv.append({"item": rng.choice(["camping stove", "rope", "duct tape", "power bank"]), "qty": 1, "unit": "pcs"})
    return inv


# ---------------------------------------------------------------------------
# Target construction
# ---------------------------------------------------------------------------
def build_target(p: dict, inv: list[dict], req: list[dict]) -> tuple[dict, list[str]]:
    have = {i["item"]: i for i in inv}
    missing, expired = [], []
    covered = 0
    for r in req:
        h = have.get(r["item"])
        is_expired = bool(h and h.get("expiry") and date.fromisoformat(h["expiry"]) < REFERENCE_DATE)
        if is_expired:
            expired.append({"item": r["item"], "expiry": h["expiry"],
                            "action": f"discard and replace with {r['qty']} {r['unit']}", "source_page": 17})
            missing.append({"item": r["item"], "quantity": f"{r['qty']} {r['unit']}", "priority": r["priority"],
                            "reason": r["reason"] + "; current stock is expired", "source_page": r["page"]})
            continue
        have_qty = h["qty"] if h else 0
        if have_qty >= r["qty"]:
            covered += 1
            continue
        gap = r["qty"] - have_qty
        reason = r["reason"] if not h else f"{r['reason']}; you have {have_qty}, need {r['qty']}"
        missing.append({"item": r["item"], "quantity": f"{gap} {r['unit']}", "priority": r["priority"],
                        "reason": reason, "source_page": r["page"]})

    prio = {"high": 0, "medium": 1, "low": 2}
    missing.sort(key=lambda m: prio[m["priority"]])

    used = {"kit_basic", "kit_extra", "kit_maintain", "documents", "earthquake", "comm_plan"}
    actions = [
        {"step": "Secure bookshelves, mirrors, TVs and the refrigerator to the wall", "source_page": 6},
        {"step": "Practise Drop, Cover, and Hold On with every household member", "source_page": 6},
        {"step": "Create a family communication plan with an out-of-area contact", "source_page": 14},
    ]
    if p["building_year"] < 2000:
        actions.insert(0, {"step": f"Get a professional structural review: the building was built in "
                                   f"{p['building_year']}, before current seismic codes", "source_page": 6})
    mobility = [m["name"] for m in p["members"] if m.get("mobility_limited")]
    if mobility:
        actions.append({"step": f"Choose accessible meeting places and plan how {', '.join(mobility)} will reach "
                                f"them", "source_page": 15})
        used.add("evacuation")
    if p["pets"]:
        actions.append({"step": "Find pet-friendly shelters in advance; public shelters may only accept service "
                                "animals", "source_page": 16})
        used.add("pets_evac")
    if expired:
        actions.append({"step": "Check the kit every six months and rotate food and water", "source_page": 17})

    n = len(p["members"])
    ages = sorted(m["age"] for m in p["members"])
    summary = (f"{n}-person household in {p['province']}, floor {p['floor']} of a {p['building_year']} building"
               f" (ages {', '.join(map(str, ages))})"
               + (f", {len(p['pets'])} pet(s)" if p["pets"] else "")
               + f". Target: {p['target_days']} days of supplies.")
    target = {
        "household_summary": summary,
        "missing_items": missing,
        "expired_items": expired,
        "actions": actions,
        "kit_completeness_pct": round(100 * covered / len(req)),
    }
    return target, sorted(used)


def build_example(rng: random.Random, idx: int) -> dict:
    profile = sample_profile(rng)
    req = required_items(profile)
    inv = sample_inventory(rng, req)
    target, used = build_target(profile, inv, req)

    keys = used + rng.sample(DISTRACTORS, rng.randint(0, 2))
    rng.shuffle(keys)
    context = "\n".join(f"[p.{PASSAGES[k][0]}] {PASSAGES[k][1]}" for k in keys)

    user = (f"Reference date: {REFERENCE_DATE.isoformat()}\n\n"
            f"Household profile:\n{json.dumps(profile, ensure_ascii=False)}\n\n"
            f"Current kit inventory:\n{json.dumps(inv, ensure_ascii=False)}\n\n"
            f"Guide excerpts:\n{context}")
    return {
        "id": f"ex{idx:04d}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", type=int, default=400)
    ap.add_argument("--val", type=int, default=50)
    ap.add_argument("--test", type=int, default=50)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    total = args.train + args.val + args.test
    examples = [build_example(rng, i) for i in range(total)]
    splits = {"train": examples[:args.train],
              "val": examples[args.train:args.train + args.val],
              "test": examples[args.train + args.val:]}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"seed": args.seed, "reference_date": REFERENCE_DATE.isoformat(),
            "source": "FEMA P-2064 Are You Ready? (2021), printed page numbers",
            "sizes": {k: len(v) for k, v in splits.items()},
            "note": "Household profiles and inventories are synthetic. Targets are rule-based."}
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta["sizes"]))


if __name__ == "__main__":
    main()
