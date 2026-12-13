"""Structured data in SQLite.

Tables
    provinces     – 20 Turkish provinces with coordinates and a cold-climate flag
    earthquakes   – USGS catalogue of M4+ events in/around Turkey since 2000 (real data)
    households    – demo households (synthetic, no real personal data)
    members       – household members (age, medication, glasses, mobility)
    pets          – household pets
    kit_items     – emergency kit inventory with quantities and expiry dates

The database answers the parts an LLM is bad at: exact date comparisons (expired items),
arithmetic (required quantities) and aggregation (earthquake history near a province).
"""

from __future__ import annotations

import math
import sqlite3
from datetime import date, datetime, timezone

import requests

from .config import DB_PATH

USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
TURKEY_BBOX = dict(minlatitude=35.8, maxlatitude=42.1, minlongitude=25.6, maxlongitude=44.8)

PROVINCES = [  # name, lat, lon, cold climate
    ("Istanbul", 41.01, 28.98, 0), ("Izmir", 38.42, 27.14, 0), ("Ankara", 39.93, 32.86, 1),
    ("Bursa", 40.19, 29.06, 0), ("Kocaeli", 40.77, 29.94, 0), ("Sakarya", 40.78, 30.40, 0),
    ("Duzce", 40.84, 31.16, 0), ("Hatay", 36.20, 36.16, 0), ("Kahramanmaras", 37.58, 36.94, 0),
    ("Malatya", 38.35, 38.31, 1), ("Adiyaman", 37.76, 38.28, 0), ("Gaziantep", 37.07, 37.38, 0),
    ("Erzurum", 39.90, 41.27, 1), ("Van", 38.49, 43.38, 1), ("Bingol", 38.88, 40.50, 1),
    ("Elazig", 38.67, 39.22, 1), ("Denizli", 37.78, 29.09, 0), ("Antalya", 36.90, 30.70, 0),
    ("Manisa", 38.61, 27.43, 0), ("Canakkale", 40.15, 26.41, 0),
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS provinces (name TEXT PRIMARY KEY, lat REAL, lon REAL, cold_climate INTEGER);
CREATE TABLE IF NOT EXISTS earthquakes (
    id TEXT PRIMARY KEY, time TEXT, magnitude REAL, depth_km REAL, lat REAL, lon REAL,
    place TEXT, nearest_province TEXT, distance_km REAL);
CREATE INDEX IF NOT EXISTS eq_prov ON earthquakes(nearest_province);
CREATE TABLE IF NOT EXISTS households (
    id INTEGER PRIMARY KEY, label TEXT, province TEXT REFERENCES provinces(name),
    building_year INTEGER, floor INTEGER, target_days INTEGER);
CREATE TABLE IF NOT EXISTS members (
    household_id INTEGER REFERENCES households(id), name TEXT, age INTEGER, sex TEXT,
    prescription_meds INTEGER DEFAULT 0, wears_glasses INTEGER DEFAULT 0, mobility_limited INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS pets (household_id INTEGER REFERENCES households(id), kind TEXT);
CREATE TABLE IF NOT EXISTS kit_items (
    household_id INTEGER REFERENCES households(id), item TEXT, qty REAL, unit TEXT, expiry TEXT);
"""


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(a))


def nearest_province(lat: float, lon: float) -> tuple[str, float]:
    return min(((n, haversine_km(lat, lon, la, lo)) for n, la, lo, _ in PROVINCES), key=lambda x: x[1])


def fetch_usgs_catalog(start: str = "2000-01-01", min_mag: float = 4.0) -> list[dict]:
    """Download the historical catalogue once (offline afterwards)."""
    params = dict(format="geojson", starttime=start, minmagnitude=min_mag, orderby="time", limit=20000,
                  **TURKEY_BBOX)
    feats = requests.get(USGS_URL, params=params, timeout=60).json()["features"]
    rows = []
    for f in feats:
        lon, lat, depth = f["geometry"]["coordinates"]
        prov, dist = nearest_province(lat, lon)
        rows.append(dict(id=f["id"], time=datetime.fromtimestamp(f["properties"]["time"] / 1000, timezone.utc)
                         .isoformat(timespec="seconds"), magnitude=f["properties"]["mag"], depth_km=depth,
                         lat=lat, lon=lon, place=f["properties"]["place"], nearest_province=prov,
                         distance_km=round(dist, 1)))
    return rows


DEMO_HOUSEHOLDS = [
    dict(label="Yilmaz family (Istanbul, old building)", province="Istanbul", building_year=1985, floor=4, target_days=7,
         members=[("Ayse", 72, "F", 1, 1, 1), ("Mehmet", 45, "M", 0, 0, 0), ("Elif", 41, "F", 0, 1, 0),
                  ("Can", 8, "M", 0, 0, 0)],
         pets=["cat"],
         kit=[("drinking water", 30, "L", "2025-06-01"), ("drinking water", 40, "L", "2027-09-01"),
              ("non-perishable food", 14, "person-days", "2026-03-15"), ("first aid kit", 1, "kit", None),
              ("flashlight", 1, "pcs", None), ("whistle", 1, "pcs", None),
              ("prescription medications", 3, "days supply", "2026-11-20"), ("cash", 1, "reserve", None)]),
    dict(label="Student flat (Kahramanmaras)", province="Kahramanmaras", building_year=2019, floor=2, target_days=3,
         members=[("Emre", 21, "M", 0, 1, 0), ("Kerem", 22, "M", 0, 0, 0)], pets=[],
         kit=[("drinking water", 24, "L", "2027-02-01"), ("non-perishable food", 6, "person-days", "2027-05-01"),
              ("flashlight", 1, "pcs", None), ("extra batteries", 1, "set", "2025-12-01"),
              ("N95 masks", 4, "pcs", None), ("whistle", 2, "pcs", None)]),
    dict(label="Young family with a baby (Izmir)", province="Izmir", building_year=1998, floor=1, target_days=3,
         members=[("Zeynep", 31, "F", 0, 0, 0), ("Burak", 34, "M", 0, 0, 0), ("Deniz", 0, "F", 0, 0, 0)],
         pets=["dog"],
         kit=[("drinking water", 20, "L", "2027-01-01"), ("infant formula and diapers", 2, "days supply", "2026-10-01"),
              ("first aid kit", 1, "kit", None), ("battery or hand crank radio", 1, "pcs", None)]),
    dict(label="Retired couple (Erzurum)", province="Erzurum", building_year=2008, floor=0, target_days=14,
         members=[("Hasan", 76, "M", 1, 1, 0), ("Fatma", 71, "F", 1, 1, 1)], pets=[],
         kit=[("drinking water", 60, "L", "2027-04-01"), ("non-perishable food", 20, "person-days", "2027-01-10"),
              ("warm blanket or sleeping bag", 2, "pcs", None), ("prescription medications", 14, "days supply",
                                                                   "2027-02-01"),
              ("first aid kit", 1, "kit", None), ("flashlight", 1, "pcs", None)]),
]


def build_db(fetch: bool = True) -> dict:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = connect()
    con.executescript("DROP TABLE IF EXISTS kit_items; DROP TABLE IF EXISTS pets; DROP TABLE IF EXISTS members;"
                      "DROP TABLE IF EXISTS households; DROP TABLE IF EXISTS provinces;")
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO provinces VALUES (?,?,?,?)", PROVINCES)
    if fetch:
        rows = fetch_usgs_catalog()
        con.execute("DELETE FROM earthquakes")
        con.executemany("INSERT OR REPLACE INTO earthquakes VALUES (:id,:time,:magnitude,:depth_km,:lat,:lon,"
                        ":place,:nearest_province,:distance_km)", rows)
    for i, h in enumerate(DEMO_HOUSEHOLDS, 1):
        con.execute("INSERT INTO households VALUES (?,?,?,?,?,?)",
                    (i, h["label"], h["province"], h["building_year"], h["floor"], h["target_days"]))
        con.executemany("INSERT INTO members VALUES (?,?,?,?,?,?,?)", [(i, *m) for m in h["members"]])
        con.executemany("INSERT INTO pets VALUES (?,?)", [(i, p) for p in h["pets"]])
        con.executemany("INSERT INTO kit_items VALUES (?,?,?,?,?)", [(i, *k) for k in h["kit"]])
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("provinces", "earthquakes", "households", "members", "kit_items")}
    con.close()
    return counts


# ---------------------------------------------------------------- queries used by the app
def list_households(con) -> list[dict]:
    return [dict(r) for r in con.execute("SELECT id, label FROM households ORDER BY id")]


def household_profile(con, hid: int) -> dict:
    """Profile in the same JSON shape the fine-tuned model was trained on."""
    h = dict(con.execute("SELECT * FROM households WHERE id=?", (hid,)).fetchone())
    members = []
    for m in con.execute("SELECT * FROM members WHERE household_id=?", (hid,)):
        d = {"name": m["name"], "age": m["age"], "sex": m["sex"]}
        for k in ("prescription_meds", "wears_glasses", "mobility_limited"):
            if m[k]:
                d[k] = True
        members.append(d)
    pets = [r["kind"] for r in con.execute("SELECT kind FROM pets WHERE household_id=?", (hid,))]
    return {"province": h["province"], "building_year": h["building_year"], "floor": h["floor"],
            "target_days": h["target_days"], "members": members, "pets": pets}


def kit_inventory(con, hid: int, today: str) -> list[dict]:
    """Current usable stock: expired rows are excluded; quantities of the same item are summed."""
    rows = con.execute("""SELECT item, SUM(qty) AS qty, unit, MIN(expiry) AS expiry FROM kit_items
                          WHERE household_id=? AND (expiry IS NULL OR expiry >= ?)
                          GROUP BY item, unit""", (hid, today))
    out = []
    for r in rows:
        d = {"item": r["item"], "qty": int(r["qty"]) if r["qty"] == int(r["qty"]) else r["qty"], "unit": r["unit"]}
        if r["expiry"]:
            d["expiry"] = r["expiry"]
        out.append(d)
    return out


def expired_items(con, hid: int, today: str) -> list[dict]:
    """Exact SQL date comparison (the fine-tuned model was weak at this: F1 0.47)."""
    return [dict(r) for r in con.execute(
        "SELECT item, qty, unit, expiry FROM kit_items WHERE household_id=? AND expiry < ? ORDER BY expiry",
        (hid, today))]


def quake_history(con, province: str, radius_km: float = 150, since: str = "2000-01-01") -> dict:
    """Aggregate statistics of past earthquakes near a province."""
    lat, lon = con.execute("SELECT lat, lon FROM provinces WHERE name=?", (province,)).fetchone()
    rows = [dict(r) for r in con.execute("SELECT * FROM earthquakes WHERE time >= ?", (since,))]
    near = [r for r in rows if haversine_km(lat, lon, r["lat"], r["lon"]) <= radius_km]
    near.sort(key=lambda r: -r["magnitude"])
    by_band = {"M4-4.9": 0, "M5-5.9": 0, "M6+": 0}
    for r in near:
        by_band["M6+" if r["magnitude"] >= 6 else "M5-5.9" if r["magnitude"] >= 5 else "M4-4.9"] += 1
    return {"province": province, "radius_km": radius_km, "since": since, "total": len(near), "by_magnitude": by_band,
            "strongest": [{k: r[k] for k in ("time", "magnitude", "place")} for r in near[:5]]}


def today_iso() -> str:
    return date.today().isoformat()
