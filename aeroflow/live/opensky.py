"""OpenSky Network REST client (state vectors in a bounding box).

Docs: https://openskynetwork.github.io/opensky-api/rest.html
Auth: OAuth2 client credentials (basic auth was retired on March 18, 2026).
Limits: 4,000 credits/day registered, 400 anonymous; a box of <= 25 square degrees costs 1.
Terms: research and non-commercial use.

OpenSky gives positions only: no schedules, gates, flight numbers or aircraft type.
An ADS-B on_ground flag is not proof that an aircraft reached a gate.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional, Tuple

API = "https://opensky-network.org/api/states/all"
TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
UA = "AeroFlowAI-student-project/0.1 (SCHM 3310 educational prototype)"

# State vector indices (OpenSky REST docs)
FIELDS = ["icao24", "callsign", "origin_country", "time_position", "last_contact", "longitude", "latitude",
          "baro_altitude", "on_ground", "velocity", "true_track", "vertical_rate", "sensors", "geo_altitude",
          "squawk", "spi", "position_source", "category"]


def parse_states(payload: dict) -> list:
    out = []
    for sv in payload.get("states") or []:
        d = {k: (sv[i] if i < len(sv) else None) for i, k in enumerate(FIELDS)}
        d["callsign"] = (d["callsign"] or "").strip()
        d["typecode"] = sv[len(FIELDS)] if len(sv) > len(FIELDS) else None   # only adsb.fi supplies it
        if d["latitude"] is None or d["longitude"] is None:
            continue                       # no position: nothing to plot, never invent one
        out.append(d)
    return out


class OpenSkyClient:
    def __init__(self, cfg, timeout: float = 20.0):
        self.cfg, self.timeout = cfg, timeout
        self._token: Optional[str] = None
        self._token_exp = 0.0
        self.remaining: Optional[int] = None
        self.retry_after = 0.0

    def _get_token(self) -> Optional[str]:
        if not self.cfg.authenticated:
            return None
        if self._token and time.time() < self._token_exp - 60:
            return self._token
        body = urllib.parse.urlencode({"grant_type": "client_credentials", "client_id": self.cfg.client_id,
                                       "client_secret": self.cfg.client_secret}).encode()
        req = urllib.request.Request(TOKEN_URL, data=body, headers={"User-Agent": UA,
                                     "Content-Type": "application/x-www-form-urlencoded"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            d = json.load(r)
        self._token = d["access_token"]
        self._token_exp = time.time() + float(d.get("expires_in", 1800))
        return self._token

    def fetch(self) -> Tuple[Optional[dict], dict]:
        """Return (payload or None, meta). Never fabricates data on failure."""
        meta = {"source": "opensky", "authenticated": self.cfg.authenticated, "error": None,
                "credits_remaining": self.remaining}
        if time.time() < self.retry_after:
            meta["error"] = f"rate limited; retry in {int(self.retry_after - time.time())} s"
            return None, meta
        q = urllib.parse.urlencode({"lamin": self.cfg.lamin, "lomin": self.cfg.lomin,
                                    "lamax": self.cfg.lamax, "lomax": self.cfg.lomax, "extended": 1})
        headers = {"User-Agent": UA}
        try:
            tok = self._get_token()
            if tok:
                headers["Authorization"] = "Bearer " + tok
            req = urllib.request.Request(API + "?" + q, headers=headers)
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                rem = r.headers.get("X-Rate-Limit-Remaining")
                self.remaining = int(rem) if rem and rem.isdigit() else self.remaining
                payload = json.load(r)
            meta["credits_remaining"] = self.remaining
            return payload, meta
        except urllib.error.HTTPError as e:
            if e.code == 429:
                ra = e.headers.get("X-Rate-Limit-Retry-After-Seconds") or "300"
                self.retry_after = time.time() + float(ra)
                meta["error"] = f"HTTP 429 rate limit; retry after {ra} s"
            elif e.code in (401, 403):
                self._token = None
                meta["error"] = f"HTTP {e.code}: check OPENSKY_CLIENT_ID / OPENSKY_CLIENT_SECRET"
            else:
                meta["error"] = f"HTTP {e.code}"
            return None, meta
        except Exception as e:  # network down, DNS, timeout, bad JSON
            meta["error"] = f"{type(e).__name__}: {e}"
            return None, meta
