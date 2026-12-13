"""Live external API: USGS Earthquake Hazards Program (FDSN event web service).

No API key. Used at question time to show recent earthquakes around the user's province, which
the static PDF and the stored catalogue cannot provide.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import requests

USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
_cache: dict[tuple, tuple[float, dict]] = {}
CACHE_SECONDS = 300  # respect the free service: at most one call per province every 5 minutes


def recent_quakes(lat: float, lon: float, days: int = 365, radius_km: int = 300, min_mag: float = 2.5,
                  limit: int = 10) -> dict:
    key = (round(lat, 2), round(lon, 2), days, radius_km, min_mag, limit)
    if key in _cache and time.time() - _cache[key][0] < CACHE_SECONDS:
        return _cache[key][1]
    start = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    params = dict(format="geojson", starttime=start, latitude=lat, longitude=lon, maxradiuskm=radius_km,
                  minmagnitude=min_mag, orderby="time", limit=limit)
    t0 = time.time()
    data, error = None, ""
    for attempt in range(3):  # the network here drops connections now and then: retry with back-off
        try:
            data = requests.get(USGS_URL, params=params, timeout=15).json()
            break
        except (requests.RequestException, ValueError) as e:
            error = str(e)
            time.sleep(1.5 * (attempt + 1))
    if data is None:
        return {"ok": False, "error": error, "count": 0, "quakes": [], "source": "USGS Earthquake API (live)"}
    quakes = []
    for f in data.get("features", []):
        p = f["properties"]
        lon, lat = f["geometry"]["coordinates"][:2]
        quakes.append({"time": datetime.fromtimestamp(p["time"] / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                       "magnitude": p["mag"], "place": p["place"], "lat": lat, "lon": lon, "url": p["url"]})
    out = {"ok": True, "days": days, "radius_km": radius_km, "min_mag": min_mag, "count": len(quakes),
           "quakes": quakes, "latency_s": round(time.time() - t0, 2), "source": "USGS Earthquake API (live)"}
    _cache[key] = (time.time(), out)
    return out
