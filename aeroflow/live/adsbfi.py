"""adsb.fi open-data client, used where OpenSky is unreachable (OpenSky warns that it may block
cloud providers, so the hosted copy of the app uses this feed).

Docs: https://github.com/adsbfi/opendata  ·  radius endpoint, 1 request per second, personal /
non-commercial use with attribution. Responses are converted to OpenSky's state-vector layout
so the tracker, recordings and replay work unchanged; adsb.fi's aircraft type code is kept as
an extra field ("typecode").
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Optional, Tuple

from .opensky import FIELDS, UA

API = "https://opendata.adsb.fi/api/v3/lat/{lat:.4f}/lon/{lon:.4f}/dist/{nm}"
RADIUS_NM = 45                      # about 83 km: the same area as the OpenSky box around Logan
FT, KT, FPM = 0.3048, 0.514444, 0.00508
# ADS-B emitter category (A0..C7) -> OpenSky's numeric category
CATEGORY = {**{f"A{i}": i + 1 for i in range(8)}, **{f"B{i}": i + 8 for i in range(1, 8)},
            **{f"C{i}": i + 15 for i in range(0, 4)}}


def to_state(a: dict, now: float) -> Optional[list]:
    hexid = (a.get("hex") or "").lower().lstrip("~")
    if not hexid or a.get("lat") is None or a.get("lon") is None:
        return None
    alt = a.get("alt_baro")
    on_ground = alt == "ground"
    num = lambda v, k: None if not isinstance(v, (int, float)) else v * k
    d = {"icao24": hexid, "callsign": (a.get("flight") or "").strip(), "origin_country": None,
         "time_position": now - float(a.get("seen_pos", a.get("seen", 0)) or 0),
         "last_contact": now - float(a.get("seen", 0) or 0),
         "longitude": a["lon"], "latitude": a["lat"],
         "baro_altitude": None if on_ground else num(alt, FT), "on_ground": on_ground,
         "velocity": num(a.get("gs"), KT), "true_track": a.get("track"),
         "vertical_rate": num(a.get("baro_rate", a.get("geom_rate")), FPM), "sensors": None,
         "geo_altitude": num(a.get("alt_geom"), FT), "squawk": a.get("squawk"), "spi": bool(a.get("spi")),
         "position_source": 2 if a.get("type") == "mlat" else 0,
         "category": CATEGORY.get(a.get("category") or "", 0)}
    return [d[k] for k in FIELDS] + [a.get("t")]


class AdsbFiClient:
    def __init__(self, cfg, timeout: float = 20.0):
        self.cfg, self.timeout = cfg, timeout
        self.retry_after = 0.0

    def fetch(self) -> Tuple[Optional[dict], dict]:
        """Return (OpenSky-style payload or None, meta). Never fabricates data on failure."""
        meta = {"source": "adsbfi", "authenticated": False, "error": None, "credits_remaining": None}
        if time.time() < self.retry_after:
            meta["error"] = f"rate limited; retry in {int(self.retry_after - time.time())} s"
            return None, meta
        url = API.format(lat=self.cfg.airport_lat, lon=self.cfg.airport_lon, nm=RADIUS_NM)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.load(r)
            now = time.time()
            states = [s for s in (to_state(a, now) for a in data.get("ac") or data.get("aircraft") or []) if s]
            return {"time": int(now), "states": states, "source": "adsb.fi"}, meta
        except urllib.error.HTTPError as e:
            if e.code == 429:
                self.retry_after = time.time() + 60
            meta["error"] = f"adsb.fi HTTP {e.code}"
            return None, meta
        except Exception as e:  # network down, DNS, timeout, bad JSON
            meta["error"] = f"adsb.fi {type(e).__name__}: {e}"
            return None, meta
