"""Track live aircraft near the airport and infer landings and departures.

Provenance: positions are LIVE_OBSERVED (OpenSky); statuses and landing/departure
events are INFERRED by the rules below. A landing means "ADS-B shows the aircraft
transitioned from airborne to on-ground close to the airport", not "reached a gate".
"""
from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

AIRLINES = {
    "AAL": "American", "DAL": "Delta", "UAL": "United", "JBU": "JetBlue", "SWA": "Southwest", "ASA": "Alaska",
    "NKS": "Spirit", "FFT": "Frontier", "RPA": "Republic", "EDV": "Endeavor", "SKW": "SkyWest", "ENY": "Envoy",
    "PDT": "Piedmont", "JIA": "PSA", "GJS": "GoJet", "AAY": "Allegiant", "SCX": "Sun Country", "MXY": "Breeze",
    "HAL": "Hawaiian", "BAW": "British Airways", "VIR": "Virgin Atlantic", "EIN": "Aer Lingus", "DLH": "Lufthansa",
    "AFR": "Air France", "KLM": "KLM", "ACA": "Air Canada", "JZA": "Jazz", "IBE": "Iberia", "ICE": "Icelandair",
    "TAP": "TAP Air Portugal", "UAE": "Emirates", "QTR": "Qatar Airways", "THY": "Turkish", "CPA": "Cathay Pacific",
    "JAL": "Japan Airlines", "KAL": "Korean Air", "SWR": "Swiss", "ITY": "ITA Airways", "AMX": "Aeromexico",
    "CMP": "Copa", "KAP": "Cape Air", "POE": "Porter", "FDX": "FedEx", "UPS": "UPS", "CKS": "Kalitta", "PTB": "PenAir",
    "ASH": "Mesa", "QXE": "Horizon", "GTI": "Atlas Air", "ATN": "ATI", "ABX": "ABX Air"}

# Callsign prefixes of regional operators (smaller jets, 50-76 seats) and of small props
REGIONAL = {"RPA", "EDV", "ENY", "SKW", "PDT", "JIA", "GJS", "JZA", "PTB", "ASH", "QXE"}
SMALL_PROP = {"KAP"}

ON_GROUND_KM = 4.5        # on-ground within this distance of the reference point = at the airport
LANDING_PREV_KM = 20.0    # the previous airborne fix must be this close for a landing to be inferred
STALE_S = 60.0            # a position older than this is shown as stale
FORGET_S = 900.0          # tracks unseen this long are dropped
DEPART_CLIMB_KM = 45.0    # an aircraft climbing within this distance after leaving the ground has departed
MAX_TRANSITION_GAP_S = 900.0  # an air/ground change across a longer data gap is not timed (unknown when it happened)


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2) -> float:
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def angle_diff(a, b) -> float:
    return abs((a - b + 180) % 360 - 180)


def _ts(v, now):
    return now if v is None else v


CARGO = {"FDX", "UPS", "CKS", "GTI", "ATN", "ABX"}


def commercial(callsign: str):
    """(True, reason) for a scheduled passenger airline flight: an airline ICAO callsign (3 letters + a
    flight number) from AIRLINES. Cargo, small props, private, military, police, and registrations
    (N123AB) are not: their turnarounds are not the passenger turnaround the simulation models."""
    cs = (callsign or "").strip().upper()
    if not cs:
        return False, "no callsign"
    pre = cs[:3]
    if not (len(cs) > 3 and pre.isalpha() and cs[3].isdigit()):
        return False, "not an airline callsign (private, military or registration)"
    if pre in CARGO:
        return False, "cargo flight"
    if pre in SMALL_PROP:
        return False, "small propeller aircraft (passenger turnaround not modelled)"
    if pre not in AIRLINES:
        return False, f"operator {pre} not in the airline list"
    return True, "passenger airline flight"


def sampled(icao24: str, one_in: int) -> bool:
    """Deterministic 1-in-N choice of which real arrivals feed the simulated pier."""
    h = int(hashlib.sha256(icao24.encode()).hexdigest()[:8], 16)
    return h % one_in == 0


@dataclass
class Track:
    icao24: str
    callsign: str = ""
    last: Optional[dict] = None
    status: str = "other"
    first_seen: float = 0.0
    landed_at: Optional[float] = None
    departed_at: Optional[float] = None
    last_event: Optional[str] = None   # "landing" | "departure": events must alternate per aircraft
    trail: Deque = field(default_factory=lambda: deque(maxlen=20))


class Tracker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tracks: Dict[str, Track] = {}
        self.events: List[dict] = []         # inferred landings / departures, newest last

    def _geo(self, s: dict) -> dict:
        lat0, lon0 = self.cfg.airport_lat, self.cfg.airport_lon
        dist = haversine_km(s["latitude"], s["longitude"], lat0, lon0)
        alt = s["baro_altitude"] if s["baro_altitude"] is not None else s["geo_altitude"]
        to_apt = bearing_deg(s["latitude"], s["longitude"], lat0, lon0)
        return {"dist_km": dist, "alt_m": alt, "to_airport": to_apt}

    def classify(self, s: dict, g: dict) -> str:
        if s["on_ground"]:
            return "ground_airport" if g["dist_km"] <= ON_GROUND_KM else "ground_other"
        alt, vr, trk = g["alt_m"], s["vertical_rate"], s["true_track"]
        if alt is not None and alt < 3500 and g["dist_km"] < 45:
            if vr is not None and vr < -1.0 and trk is not None and angle_diff(trk, g["to_airport"]) < 60:
                return "approach"
            if vr is not None and vr > 1.5 and trk is not None and angle_diff(trk, g["to_airport"]) > 90:
                return "departing"
        return "en_route"

    def update(self, states: List[dict], now: float) -> List[dict]:
        new_events = []
        seen = set()
        for s in states:
            g = self._geo(s)
            s.update(g)
            status = self.classify(s, g)
            t = self.tracks.get(s["icao24"])
            if t is None:
                t = self.tracks[s["icao24"]] = Track(s["icao24"], s["callsign"], first_seen=now)
            prev = t.last
            when = _ts(s["last_contact"], now)
            if prev is not None and when - _ts(prev["last_contact"], when) <= MAX_TRANSITION_GAP_S:
                vr = s["vertical_rate"]
                if (not prev["on_ground"]) and status == "ground_airport" \
                        and (prev["dist_km"] <= LANDING_PREV_KM or t.status == "approach") \
                        and t.last_event != "landing":
                    t.landed_at, t.last_event = when, "landing"
                    new_events.append(self._event("landing", t, s, when))
                elif prev["on_ground"] and prev["dist_km"] <= ON_GROUND_KM and not s["on_ground"] \
                        and (g["dist_km"] <= LANDING_PREV_KM or status == "departing"
                             or (g["dist_km"] <= DEPART_CLIMB_KM and vr is not None and vr > 0)) \
                        and t.last_event != "departure":
                    t.departed_at, t.last_event = when, "departure"
                    new_events.append(self._event("departure", t, s, when))
            t.callsign = s["callsign"] or t.callsign
            t.last, t.status = s, status
            t.trail.append((s["latitude"], s["longitude"]))
            seen.add(s["icao24"])
        for k in [k for k, t in self.tracks.items()
                  if k not in seen and now - _ts(t.last["last_contact"], now) > FORGET_S]:
            del self.tracks[k]
        self.events.extend(new_events)
        self.events = self.events[-200:]
        return new_events

    def _event(self, kind, t, s, when) -> dict:
        cs = s["callsign"] or t.callsign
        return {"kind": kind, "icao24": t.icao24, "callsign": cs, "airline": AIRLINES.get(cs[:3], ""),
                "t_utc": when, "sampled": sampled(t.icao24, self.cfg.sample_one_in), "provenance": "inferred",
                "commercial": commercial(cs)[0]}

    def aircraft(self, now: float) -> List[dict]:
        out = []
        for t in self.tracks.values():
            s = t.last
            age = now - _ts(s["last_contact"], now)
            cs = s["callsign"] or t.callsign
            spd = s["velocity"]
            out.append({
                "icao24": t.icao24, "callsign": cs, "airline": AIRLINES.get(cs[:3], ""),
                "lat": s["latitude"], "lon": s["longitude"],
                "alt_ft": None if s["alt_m"] is None else round(s["alt_m"] * 3.28084),
                "speed_kt": None if spd is None else round(spd * 1.94384),
                "heading": s["true_track"], "vrate_fpm": None if s["vertical_rate"] is None else round(s["vertical_rate"] * 196.85),
                "on_ground": bool(s["on_ground"]), "dist_km": round(s["dist_km"], 1),
                "eta_min": (round(s["dist_km"] * 1000 / spd / 60, 1) if t.status == "approach" and spd else None),
                "status": t.status, "age_s": round(age), "stale": age > STALE_S,
                "origin_country": s["origin_country"], "squawk": s["squawk"], "typecode": s.get("typecode"),
                "trail": list(t.trail), "sampled": sampled(t.icao24, self.cfg.sample_one_in), "commercial": commercial(cs)[0],
                "landed_utc": t.landed_at, "departed_utc": t.departed_at,
            })
        return out
