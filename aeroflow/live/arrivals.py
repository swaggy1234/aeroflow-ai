"""Live arrival register and per-aircraft Monte Carlo turnaround analysis.

Every inferred landing at Logan becomes one arrival event (deduplicated by aircraft and time).
For each event the turnaround is simulated 10,000 times from the triangular task parameters
in aeroflow/config/task_params.json for the aircraft's category, on the
sequential model and on the parallel (critical-path) model. Results are cached per event and
parameter version, so a page refresh never re-runs them.

Provenance of each field:
  OBSERVED    position, callsign, icao24, last contact, aircraft type code (adsb.fi only)
  INFERRED    landing time (air/ground transition), category from the type code
  ASSUMED     taxi-in time, turnaround target (no airline schedule is connected), load factor
  SIMULATED   task durations, turnaround distribution, critical path, ready time
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from typing import Dict, List, Optional

import numpy as np

from .tracker import AIRLINES, REGIONAL

PARAMS_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "task_params.json")
N_RUNS = 10_000
TAXI_IN = (3.0, 6.0, 12.0)          # ASSUMED triangular taxi-in, minutes (landing -> in-block)
DEDUP_S = 30 * 60                   # a second landing of the same aircraft within 30 min is the same event
LOST_S = 30 * 60                    # landed, no departure seen and not observed for 30 min -> lost from feed
LOAD = (0.6, 0.85, 1.0)             # ASSUMED load-factor triangular (no passenger counts are public)


def load_params(path: str = PARAMS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        p = json.load(f)
    p["_version"] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:12]
    return p


def tri(u, a, c, b):
    """Inverse CDF of Triangular(a, c, b), vectorized."""
    if b <= a:
        return np.full_like(u, a, dtype=float)
    F = (c - a) / (b - a)
    return np.where(u < F, a + np.sqrt(u * (b - a) * (c - a)), b - np.sqrt((1 - u) * (b - a) * (b - c)))


def tri_mean(a, c, b):
    return (a + b + c) / 3.0


def tri_var(a, c, b):
    return (a * a + b * b + c * c - a * b - a * c - b * c) / 18.0


def category_for(typecode: Optional[str], callsign: str, params: dict):
    """(category key, basis text). Never invents a type: unknown -> generic narrow-body, labelled."""
    tmap = params["typecode_to_category"]
    tc = (typecode or "").upper()
    if tc and tc in tmap:
        return tmap[tc], f"aircraft type {tc} from the feed"
    if (callsign or "")[:3].upper() in REGIONAL:
        return "regional", "regional operator (callsign prefix); aircraft type not in the feed"
    if tc:
        return "generic_narrow", f"type {tc} not in the parameter table: generic narrow-body used"
    return "generic_narrow", "aircraft type unknown: generic narrow-body used"


def _order(dag: dict) -> List[str]:
    out, seen = [], set()

    def visit(k):
        if k in seen:
            return
        for p in dag[k]["preds"]:
            visit(p)
        seen.add(k)
        out.append(k)
    for k in dag:
        visit(k)
    return out


def simulate_aircraft(params: dict, category: str, seed: int, n: int = N_RUNS) -> dict:
    """Monte Carlo for one aircraft: same draws for the sequential and the parallel model."""
    dag, tasks = params["dag"], params["categories"][category]["tasks"]
    seats = params["categories"][category]["seats"]
    order = _order(dag)
    r = np.random.default_rng(seed)
    lf = tri(r.random(n), *LOAD)
    seat = r.integers(seats[0], seats[1] + 1, n)
    pax = np.round(seat * lf)
    bags = np.round(pax * tri(r.random(n), 0.5, 0.8, 1.1))
    ref_pax = np.mean(seats) * params.get("reference_load_factor", 0.85)
    ref_bags = ref_pax * 0.8
    d = {}
    for k in order:                                 # fixed column order: reproducible draws
        t, drv = tasks[k], dag[k]["driver"]
        base = tri(r.random(n), t["min"], t["mode"], t["max"])
        f = 0.5 + 0.5 * pax / ref_pax if drv == "pax" else 0.5 + 0.5 * bags / ref_bags if drv == "bags" else 1.0
        d[k] = base * f
    taxi = tri(r.random(n), *TAXI_IN)
    seq = sum(d[k] for k in order)
    fin, crit_from = {}, {}
    for k in order:
        ps = dag[k]["preds"]
        if ps:
            starts = np.stack([fin[p] for p in ps])
            arg = np.argmax(starts, axis=0)
            fin[k] = starts.max(axis=0) + d[k]
            crit_from[k] = (ps, arg)
        else:
            fin[k] = d[k]
            crit_from[k] = ([], None)
    par = fin[order[-1]]
    # critical path per run: walk back from the last task
    last = order[-1]
    paths: Dict[str, int] = {}
    on_path = {k: np.zeros(n, bool) for k in order}
    cur = np.full(n, order.index(last))
    keys = order
    idx_of = {k: i for i, k in enumerate(keys)}
    path_codes = [[] for _ in range(n)]
    active = np.ones(n, bool)
    while active.any():
        nxt = np.full(n, -1)
        for k in keys:
            sel = active & (cur == idx_of[k])
            if not sel.any():
                continue
            on_path[k] |= sel
            for i in np.nonzero(sel)[0]:
                path_codes[i].append(k)
            ps, arg = crit_from[k]
            if ps:
                nxt[sel] = np.array([idx_of[p] for p in ps])[arg[sel]]
        cur, active = nxt, nxt >= 0
    for pc in path_codes:
        key = " → ".join(reversed(pc))
        paths[key] = paths.get(key, 0) + 1
    mu = sum(tri_mean(tasks[k]["min"], tasks[k]["mode"], tasks[k]["max"]) for k in order)
    va = sum(tri_var(tasks[k]["min"], tasks[k]["mode"], tasks[k]["max"]) for k in order)
    return {"seq": seq, "par": par, "taxi": taxi, "pax": pax, "draws": d,
            "criticality": {k: float(on_path[k].mean()) for k in order},
            "paths": sorted(({"path": k, "share": v / n} for k, v in paths.items()), key=lambda x: -x["share"])[:4],
            "analytic_reference": {"mean": mu, "variance": va,
                                   "note": "formula uses the reference-flight triangulars; the simulation also "
                                           "varies passengers and bags, so its mean can differ slightly"}}


def summarize(x: np.ndarray, target: float) -> dict:
    n = len(x)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    p = float((x > target).mean())
    q = np.percentile(x, np.arange(0, 101))
    return {"mean": round(m, 2), "sd": round(sd, 2), "p50": round(float(q[50]), 1), "p90": round(float(q[90]), 1),
            "p95": round(float(q[95]), 1),
            "mean_ci95": [round(m - 1.96 * sd / math.sqrt(n), 2), round(m + 1.96 * sd / math.sqrt(n), 2)],
            "prediction_interval_90": [round(float(q[5]), 1), round(float(q[95]), 1)],
            "p_exceed_target": round(p, 4),
            "p_exceed_ci95": [round(max(0, p - 1.96 * math.sqrt(p * (1 - p) / n)), 4),
                              round(min(1, p + 1.96 * math.sqrt(p * (1 - p) / n)), 4)],
            "quantiles": [round(float(v), 2) for v in q]}


def histogram(x: np.ndarray, bins: int = 40) -> dict:
    c, e = np.histogram(x, bins=bins)
    return {"lo": float(e[0]), "w": float(e[1] - e[0]), "counts": c.tolist(), "n": int(len(x))}


class ArrivalRegister:
    """Arrival events from tracker landings, deduplicated, with cached Monte Carlo analyses."""

    def __init__(self, cfg, params: Optional[dict] = None):
        self.cfg = cfg
        self.params = params or load_params()
        self.target = float(os.environ.get("TURNAROUND_TARGET_MIN", 60))
        self.events: Dict[str, dict] = {}            # key -> event
        self.latest: Dict[str, str] = {}             # icao24 -> latest event key
        self.cache: Dict[str, dict] = {}
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ events
    def on_landing(self, icao24: str, callsign: str, t_utc: float, typecode: Optional[str] = None,
                   kind: str = "observed_landing") -> Optional[dict]:
        if not icao24:
            return None                               # no identifier: cannot deduplicate, skip
        prev = self.events.get(self.latest.get(icao24, ""))
        if prev and abs(t_utc - prev["landing_utc"]) < DEDUP_S and prev["state"] != "departed":
            prev["duplicates"] += 1                   # repeated on-ground observation of the same arrival
            return None
        key = f"{icao24}:{int(t_utc // 60)}"
        cat, basis = category_for(typecode, callsign, self.params)
        ev = {"key": key, "icao24": icao24, "callsign": callsign or icao24, "airline": AIRLINES.get((callsign or "")[:3], ""),
              "typecode": typecode, "category": cat, "category_basis": basis,
              "landing_utc": t_utc, "landing_kind": kind, "state": "on_ground", "duplicates": 0,
              "departed_utc": None, "observed_ground_min": None, "last_seen_utc": t_utc}
        self.events[key], self.latest[icao24] = ev, key
        return ev

    def on_departure(self, icao24: str, t_utc: float) -> None:
        ev = self.events.get(self.latest.get(icao24, ""))
        if ev and ev["state"] in ("on_ground", "lost") and t_utc > ev["landing_utc"]:
            ev["state"], ev["departed_utc"] = "departed", t_utc
            ev["observed_ground_min"] = round((t_utc - ev["landing_utc"]) / 60, 1)

    def observe(self, aircraft: List[dict], now: float) -> List[dict]:
        """Freshness, aircraft already on the ground when tracking began, and aircraft lost from the feed.
        Returns the arrivals newly registered as already on the ground."""
        seen = {a["icao24"]: a for a in aircraft}
        new = []
        for a in aircraft:
            ev = self.events.get(self.latest.get(a["icao24"], ""))
            if ev:
                ev["last_seen_utc"] = now - (a.get("age_s") or 0)
                if a.get("typecode") and not ev["typecode"]:
                    ev["typecode"] = a["typecode"]
                    ev["category"], ev["category_basis"] = category_for(a["typecode"], ev["callsign"], self.params)
            elif a.get("status") == "ground_airport" and not a.get("landed_utc"):
                # on the ground when tracking began: landing time unknown, first sighting is an upper bound
                ev = self.on_landing(a["icao24"], a.get("callsign") or "", now, a.get("typecode"), kind="on_ground_at_start")
                if ev:
                    new.append(ev)
        for ev in self.events.values():
            if ev["state"] == "on_ground" and ev["icao24"] not in seen and now - ev["last_seen_utc"] > LOST_S:
                ev["state"] = "lost"                      # transponder off at the gate, or left the feed
        return new

    # ------------------------------------------------------------------ analysis
    def _sim(self, key: str, category: str) -> dict:
        ck = f"{key}|{category}|{self.params['_version']}"
        with self.lock:
            sim = self.cache.get(ck)
            if sim is None:
                seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
                sim = self.cache[ck] = simulate_aircraft(self.params, category, seed)
                sim["task_means"] = {k: round(float(v.mean()), 2) for k, v in sim["draws"].items()}
                sim["hist"] = {"parallel": histogram(sim["par"]), "sequential": histogram(sim["seq"])}
        return sim

    def analysis(self, key: str, target: Optional[float] = None, ev: Optional[dict] = None) -> Optional[dict]:
        ev = ev or self.events.get(key)
        if not ev:
            return None
        target = float(target) if target else self.target
        sim = self._sim(ev["key"], ev["category"])
        cat = self.params["categories"][ev["category"]]
        total = sim["taxi"] + sim["par"]
        q = np.percentile(total, [50, 90, 95])
        land = ev["landing_utc"]
        return {
            "event": ev, "target_min": target,
            "target_note": "ASSUMED turnaround target (in-block to pushback); no airline schedule is connected",
            "category": {"key": ev["category"], "label": cat["label"], "basis": ev["category_basis"],
                         "seats": cat["seats"], "seats_basis": cat["seats_basis"]},
            "runs": N_RUNS, "params_version": self.params["_version"],
            "parallel": summarize(sim["par"], target), "sequential": summarize(sim["seq"], target),
            "landing_to_ready": summarize(total, target + TAXI_IN[1]),
            "hist": sim["hist"], "criticality": sim["criticality"], "paths": sim["paths"],
            "task_means": sim["task_means"], "analytic_reference": sim["analytic_reference"],
            "ready_utc": {"p50": land + 60 * q[0], "p90": land + 60 * q[1], "p95": land + 60 * q[2]},
            "taxi_in_assumed": TAXI_IN,
            "task_params": {k: {**cat["tasks"][k], "label": self.params["dag"][k]["label"],
                                "res": self.params["dag"][k]["res"], "preds": self.params["dag"][k]["preds"]}
                            for k in self.params["dag"]},
            "provenance": {"observed": ["icao24", "callsign", "position", "last contact", "aircraft type code (adsb.fi)"],
                           "inferred": ["landing time", "aircraft category"],
                           "assumed": ["taxi-in 3/6/12 min", "turnaround target", "load factor 60-100%"],
                           "simulated": ["task durations", "turnaround distribution", "critical path", "ready time"]},
        }

    def analysis_for(self, icao24: str, aircraft: List[dict], now: float, target: Optional[float] = None):
        """Latest arrival event of this aircraft; for one still on approach, a PREDICTED landing from its ETA."""
        icao24 = (icao24 or "").lower()
        key = self.latest.get(icao24)
        if key:
            return self.analysis(key, target)
        a = next((x for x in aircraft if x["icao24"] == icao24), None)
        if not a or a.get("status") != "approach" or a.get("eta_min") is None:
            return None
        cat, basis = category_for(a.get("typecode"), a.get("callsign") or "", self.params)
        land = now + 60 * a["eta_min"]
        ev = {"key": f"{icao24}:pred", "icao24": icao24, "callsign": a.get("callsign") or icao24,
              "airline": a.get("airline", ""), "typecode": a.get("typecode"), "category": cat, "category_basis": basis,
              "landing_utc": land, "landing_kind": "predicted_landing", "state": "approaching", "duplicates": 0,
              "departed_utc": None, "observed_ground_min": None, "last_seen_utc": now - (a.get("age_s") or 0)}
        return self.analysis(ev["key"], target, ev)

    def summaries(self, target: Optional[float] = None) -> List[dict]:
        out = []
        for key, ev in sorted(self.events.items(), key=lambda kv: -kv[1]["landing_utc"])[:60]:
            a = self.analysis(key, target)
            out.append({"key": key, "icao24": ev["icao24"], "callsign": ev["callsign"], "airline": ev["airline"],
                        "category": a["category"]["label"], "state": ev["state"], "landing_utc": ev["landing_utc"],
                        "landing_kind": ev["landing_kind"], "typecode": ev["typecode"], "p50": a["parallel"]["p50"], "p90": a["parallel"]["p90"],
                        "p_exceed": a["parallel"]["p_exceed_target"], "ready_p50_utc": a["ready_utc"]["p50"],
                        "observed_ground_min": ev["observed_ground_min"], "last_seen_utc": ev["last_seen_utc"]})
        return out
