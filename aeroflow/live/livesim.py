"""Simulated terminal fed by real landings.

Real passenger-airline landings that ADS-B shows at the airport are handed to a SIMULATED
terminal whose size is a user setting: number of gates, wide-body gates, crews and equipment
per type, the assumed scheduled turn, and which aircraft are admitted (every commercial
landing, only ones the user picks, or a 1-in-N sample). Aircraft that find every gate busy
wait in a queue. The terminal is not a model of Logan's real terminals, gates, staffing or
equipment: those are not modelled. From touchdown on everything is simulated: taxi-in, gate,
scheduled departure (assumed: no schedule feed is connected), passengers, bags, task
durations and crews.

Each distinct configuration is its own run (keyed by a hash of the settings, so visitors who
pick the same settings share it). Runs are rebuilt in the background, never inside a web
request; both policies always see identical simulated draws, so their difference is paired.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np

from aeroflow.metrics.costs import CostParams
from aeroflow.ml import model_b as mb
from aeroflow.sim.engine import simulate
from aeroflow.sim.policies import FCFSPolicy, RollingOptPolicy
from aeroflow.sim.scenario import DEFAULT_RESOURCES, AircraftSpec, Scenario, true_duration
from aeroflow.sim.taskgraph import TASKS

from .tracker import commercial, sampled

WIDE_TYPES = {"B762", "B763", "B764", "B772", "B773", "B77L", "B77W", "B788", "B789", "B78X", "A332", "A333",
              "A338", "A339", "A343", "A346", "A359", "A35K", "A388", "B744", "B748", "MD11"}
TASK_ORDER = ["DEPLANE", "BAG_UNLOAD", "INSPECT", "FUEL", "CLEAN", "CATER", "BAG_LOAD", "BOARD", "PUSH"]


def _rng(*k):
    h = hashlib.sha256("|".join(map(str, k)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def load_types(path: str) -> Dict[str, str]:
    if not path or not os.path.exists(path):
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            k = (r.get("icao24") or "").strip().lower()
            if k:
                out[k] = (r.get("typecode") or "").strip().upper()
    return out


def train_estimator():
    """Model B on synthetic data (about a minute on one core)."""
    X, y, _ = mb.dataset(range(1000, 1080))
    est = mb.MLEstimator().fit(X, y)
    est.cv = mb.path_cv(est, range(1200, 1215))
    return est


def load_or_train_estimator():
    """MODEL_CACHE=path: load the model trained at build time (hosting with a small CPU), else train."""
    path = os.environ.get("MODEL_CACHE")
    if path and os.path.exists(path):
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)
    return train_estimator()


RTYPES = list(DEFAULT_RESOURCES)
# Default simulated terminal: 40 gates (enough for ~30 arrivals/h each holding a gate ~80 min until its
# assumed departure) and crews 4x the 8-gate defaults. ASSUMPTIONS, not Logan's real gates or staffing.
DEFAULT_SIM = {"gates": 40, "wide_gates": 6,
               "resources": {"boarding": 16, "baggage": 16, "cleaning": 12, "catering": 8, "fuel": 8,
                             "inspection": 8, "tug": 8},
               "admission": "all", "every_n": 4, "include": [], "exclude": [],
               "buffer_narrow": [65, 95], "buffer_wide": [110, 150], "window_h": 4, "travel_per_gate": 0.3}
LIMITS = {"gates": (1, 60), "resource": (1, 60), "every_n": (1, 20), "window_h": (1, 8), "buffer": (20, 300)}
HEX = re.compile(r"^[0-9a-f]{6}$")


def _clamp(v, lo, hi, default):
    try:
        return max(lo, min(hi, int(round(float(v)))))
    except (TypeError, ValueError):
        return default


def normalize_config(d: Optional[dict]) -> dict:
    """Validate a user-supplied terminal configuration; unknown keys are dropped, values clamped."""
    d = d if isinstance(d, dict) else {}
    D = DEFAULT_SIM
    c = {"gates": _clamp(d.get("gates"), *LIMITS["gates"], D["gates"])}
    c["wide_gates"] = _clamp(d.get("wide_gates"), 0, c["gates"], min(D["wide_gates"], c["gates"]))
    r = d.get("resources") if isinstance(d.get("resources"), dict) else {}
    c["resources"] = {k: _clamp(r.get(k), *LIMITS["resource"], D["resources"][k]) for k in RTYPES}
    c["admission"] = d.get("admission") if d.get("admission") in ("all", "selected", "every_n") else D["admission"]
    c["every_n"] = _clamp(d.get("every_n"), *LIMITS["every_n"], D["every_n"])
    for k in ("include", "exclude"):
        ids = d.get(k) if isinstance(d.get(k), list) else []
        c[k] = sorted({str(x).lower() for x in ids if HEX.match(str(x).lower())})[:400]
    for k in ("buffer_narrow", "buffer_wide"):
        v = d.get(k) if isinstance(d.get(k), (list, tuple)) and len(d.get(k)) == 2 else D[k]
        lo, hi = (_clamp(x, *LIMITS["buffer"], y) for x, y in zip(v, D[k]))
        c[k] = [min(lo, hi), max(lo, hi)]
    c["window_h"] = _clamp(d.get("window_h"), *LIMITS["window_h"], D["window_h"])
    try:
        c["travel_per_gate"] = round(max(0.05, min(2.0, float(d.get("travel_per_gate", D["travel_per_gate"])))), 2)
    except (TypeError, ValueError):
        c["travel_per_gate"] = D["travel_per_gate"]
    return c


class TerminalScenario(Scenario):
    """Scenario whose ramp travel is 2 min + a configurable number of minutes per gate of distance
    (the 8-gate model uses 1 min per gate, which would make a 40-gate terminal's crews drive 40 min)."""
    def __init__(self, *a, travel_per_gate: float = 0.3, **kw):
        super().__init__(*a, **kw)
        self.travel_per_gate = travel_per_gate

    def travel_time(self, from_pos, to_gate):
        a = -1 if from_pos is None else from_pos
        return 2.0 + self.travel_per_gate * abs(a - to_gate)


def config_id(c: dict) -> str:
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:10]


class LiveSim:
    def __init__(self, cfg, train: bool = True, commercial_only: bool = True, max_runs: Optional[int] = None):
        self.cfg = cfg
        self.tz = ZoneInfo(cfg.tz)
        self.cost = CostParams()
        self.types = load_types(cfg.aircraft_db_csv)
        self.commercial_only = commercial_only
        self.landings: List[dict] = []          # every detected landing (deduplicated), eligible or not
        self.origin: Optional[float] = None     # epoch seconds of the 06:00 local origin
        self.max_runs = max_runs or int(os.environ.get("MAX_SIM_CONFIGS", 4))
        self.runs: "OrderedDict[str, dict]" = OrderedDict()
        self.lock = threading.Lock()
        self.default_id = self.set_config(DEFAULT_SIM)
        self.ml = load_or_train_estimator() if train else None

    # ------------------------------------------------------------------ configuration
    def set_config(self, d: Optional[dict]) -> str:
        c = normalize_config(d)
        cid = config_id(c)
        with self.lock:
            if cid in self.runs:
                self.runs.move_to_end(cid)
            else:
                self.runs[cid] = {"cfg": c, "sims": {}, "dirty": True, "built_utc": None, "build_s": None,
                                  "admitted": [], "units": {}}
                while len(self.runs) > self.max_runs:      # drop the least recently used custom run
                    old = next(k for k in self.runs if k != getattr(self, "default_id", None))
                    del self.runs[old]
        return cid

    def touch(self, cid: Optional[str]) -> str:
        """The run to show; an unknown or evicted id falls back to the default terminal."""
        with self.lock:
            if cid in self.runs:
                self.runs.move_to_end(cid)
                return cid
        return self.default_id

    def set_origin(self, now_epoch: float) -> None:
        local = datetime.fromtimestamp(now_epoch, self.tz)
        o = local.replace(hour=6, minute=0, second=0, microsecond=0)
        if local < o:
            o -= timedelta(days=1)
        self.origin = o.timestamp()

    def minutes(self, epoch: float) -> float:
        return (epoch - self.origin) / 60.0

    # ------------------------------------------------------------------ landings
    def add_landing(self, ev: dict) -> bool:
        if any(l["icao24"] == ev["icao24"] and abs(l["t_utc"] - ev["t_utc"]) < 1800 for l in self.landings):
            return False
        ok, why = commercial(ev.get("callsign") or "")
        if not self.commercial_only:
            ok, why = True, "demo / test traffic: all landings eligible"
        with self.lock:
            self.landings.append({**ev, "eligible": ok, "eligibility": why})
            self.landings = self.landings[-3000:]
            for r in self.runs.values():
                r["dirty"] = True
        return True

    def admitted(self, c: dict, now_epoch: float) -> List[dict]:
        start = now_epoch - c["window_h"] * 3600
        out = []
        for ev in self.landings:
            if not ev["eligible"] or ev["t_utc"] < start or ev["t_utc"] > now_epoch:
                continue
            k = ev["icao24"]
            if c["admission"] == "selected" and k not in c["include"]:
                continue
            if c["admission"] == "every_n" and not sampled(k, c["every_n"]):
                continue
            if c["admission"] == "all" and k in c["exclude"]:
                continue
            out.append(ev)
        return sorted(out, key=lambda e: e["t_utc"])

    def _spec(self, i: int, ev: dict, c: Optional[dict] = None) -> AircraftSpec:
        c = c or DEFAULT_SIM
        r = _rng(ev["icao24"], int(ev["t_utc"] // 60))
        tc = (ev.get("typecode") or self.types.get(ev["icao24"].lower(), "") or "").upper()
        cat = "wide" if tc in WIDE_TYPES else "narrow"
        seats = int(r.integers(250, 301)) if cat == "wide" else int(r.integers(140, 191))
        pax = int(round(seats * float(np.clip(r.beta(17, 3.2), 0.4, 1.0))))
        bags = int(round(pax * float(r.uniform(0.6, 1.1))))
        t_in = self.minutes(ev["t_utc"]) + self.cfg.taxi_in_min
        lo, hi = c["buffer_wide"] if cat == "wide" else c["buffer_narrow"]
        buffer = float(r.uniform(lo, hi))                  # assumed schedule
        hour = (6 * 60 + t_in) / 60.0 % 24
        durs = {t: true_duration(t, cat, pax, bags, hour, float(_rng(ev["icao24"], t, int(ev["t_utc"])).lognormal(-0.03, 0.25)))
                for t in TASKS}
        ev["type_code"], ev["category"] = tc or None, cat
        ev["category_basis"] = ("aircraft type from the feed" if ev.get("typecode") else
                                "aircraft database" if tc else "assumed narrow-body: type unknown")
        return AircraftSpec(i, ev["callsign"] or ev["icao24"], cat, seats, pax, bags, t_in, t_in + buffer, 0.0, durs)

    # ------------------------------------------------------------------ simulation
    def _build(self, c: dict, now_epoch: float):
        adm = self.admitted(c, now_epoch)
        if self.origin is None or not adm:
            return {}, adm, {}
        specs = [self._spec(i, dict(ev), c) for i, ev in enumerate(adm)]
        wide = list(range(min(c["wide_gates"], c["gates"])))
        sc = TerminalScenario("live", 0, specs, c["gates"], wide, dict(c["resources"]), [], horizon=4 * 24 * 60.0,
                              travel_per_gate=c["travel_per_gate"])
        pols = {"fcfs": FCFSPolicy()}
        if self.ml is not None:
            pols["ai"] = RollingOptPolicy(self.ml, self.cost, horizon=5.0, alpha=1.0, name="4_opt_ml_predictions")
        sims = {k: simulate(sc, p) for k, p in pols.items()}
        units = {}
        for k, sim in sims.items():
            per = {}
            for i, a in sim.ac.items():
                for n, ts in a.tasks.items():
                    if ts.unit and ts.assign_t is not None:
                        per.setdefault(ts.unit, []).append((ts.assign_t, ts.start, ts.end, a.gate))
            units[k] = {u: sorted(v, key=lambda x: x[0]) for u, v in per.items()}
        return sims, adm, units

    def rebuild_run(self, cid: str, now_epoch: Optional[float] = None) -> None:
        now_epoch = time.time() if now_epoch is None else now_epoch
        with self.lock:
            run = self.runs.get(cid)
            if run is None:
                return
            run["dirty"] = False
            c = run["cfg"]
        t0 = time.time()
        sims, adm, units = self._build(c, now_epoch)
        with self.lock:
            if cid in self.runs:
                self.runs[cid].update(sims=sims, admitted=adm, units=units, built_utc=now_epoch,
                                      build_s=round(time.time() - t0, 2))

    def rebuild_dirty(self, now_epoch: Optional[float] = None) -> int:
        with self.lock:
            ids = [k for k, r in self.runs.items() if r["dirty"]]
        for k in ids:
            self.rebuild_run(k, now_epoch)
        return len(ids)

    def mark_all_dirty(self) -> None:
        with self.lock:
            for r in self.runs.values():
                r["dirty"] = True

    def rebuild(self, now_epoch: Optional[float] = None) -> None:
        """Rebuild every run now (tests, replay); the server uses rebuild_dirty in a worker thread."""
        self.mark_all_dirty()
        self.rebuild_dirty(now_epoch)

    @staticmethod
    def _state(ts, t):
        if ts.end is not None and t >= ts.end: return "done"
        if ts.start is not None and t >= ts.start: return "work"
        if ts.assign_t is not None and t >= ts.assign_t: return "enroute"
        if ts.eligible_t is not None and t >= ts.eligible_t: return "wait"
        return "blocked"

    def _policy_view(self, sim, unit_tasks: dict, t: float) -> dict:
        acs, queue, taxiing = [], [], []
        departed = ontime = waiting = late_now = 0
        delay = 0.0
        gate_wait, ready_min = [], []
        for a in sim.ac.values():
            s = a.spec
            if s.arrival > t:
                taxiing.append({"flight": s.flight_id, "mins_to_block": round(s.arrival - t, 1)})
                continue
            ib = a.in_block if a.in_block is not None and a.in_block <= t else None
            gate_wait.append((ib if ib is not None else t) - s.arrival)
            if ib is not None and a.ready_t is not None and a.ready_t <= t:
                ready_min.append(a.ready_t - a.in_block)
            if a.off_block is not None and a.off_block <= t:
                departed += 1
                ontime += int(a.off_block - s.sched_out < 15)
                delay += max(0.0, a.off_block - s.sched_out)
                continue
            if t > s.sched_out:
                delay += t - s.sched_out
                late_now += 1
            if ib is None:
                queue.append({"flight": s.flight_id, "wait_min": round(t - s.arrival, 1), "category": s.category})
                continue
            st = [self._state(a.tasks[n], t) for n in TASK_ORDER]
            waiting += st.count("wait")
            acs.append({"flight": s.flight_id, "gate": a.gate, "category": s.category,
                        "in_block_min": a.in_block, "sched_out_min": s.sched_out,
                        "ready": a.ready_t is not None and a.ready_t <= t,
                        "late": t >= s.sched_out, "tasks": st, "pred_off_block_min": a.off_block})
        units, busy = [], 0
        for u in sim.units.values():
            L = unit_tasks.get(u.uid, [])
            cur = [x for x in L if x[0] <= t]
            if not cur:
                units.append({"uid": u.uid, "rtype": u.rtype, "mode": "idle", "pos": None}); continue
            a0, st0, en0, g = cur[-1]
            prev = cur[-2][3] if len(cur) > 1 else None
            if st0 is None or t < st0:
                units.append({"uid": u.uid, "rtype": u.rtype, "mode": "enroute", "pos": prev, "to": g,
                              "frac": 0 if st0 is None else (t - a0) / max(0.01, st0 - a0)}); busy += 1
            elif en0 is None or t < en0:
                units.append({"uid": u.uid, "rtype": u.rtype, "mode": "work", "pos": g}); busy += 1
            else:
                units.append({"uid": u.uid, "rtype": u.rtype, "mode": "idle", "pos": g})
        taxiing.sort(key=lambda x: x["mins_to_block"])
        queue.sort(key=lambda x: -x["wait_min"])
        mean = lambda v: round(float(np.mean(v)), 1) if v else None
        return {"aircraft": acs, "queue": queue[:60], "taxiing": taxiing, "units": units,
                "counters": {"admitted": len(sim.ac), "departed": departed, "on_time": ontime,
                             "holding": len(queue), "waiting_tasks": waiting, "late_now": late_now,
                             "delay_so_far_min": round(delay), "gate_wait_mean_min": mean(gate_wait),
                             "ready_mean_min": mean(ready_min), "units_busy": busy, "units_total": len(sim.units)}}

    def snapshot(self, now_epoch: float, cid: Optional[str] = None) -> dict:
        if self.origin is None:
            return {"ready": False}
        cid = self.touch(cid)
        with self.lock:
            run = dict(self.runs[cid])
            landings = list(self.landings)
        c, t = run["cfg"], self.minutes(now_epoch)
        start = now_epoch - c["window_h"] * 3600
        adm_ids = {(e["icao24"], e["t_utc"]) for e in run["admitted"]}
        recent = [{"icao24": l["icao24"], "callsign": l.get("callsign"), "airline": l.get("airline", ""),
                   "t_utc": l["t_utc"], "eligible": l["eligible"], "eligibility": l["eligibility"],
                   "admitted": (l["icao24"], l["t_utc"]) in adm_ids}
                  for l in landings if l["t_utc"] >= start][-200:]
        out = {"ready": True, "t_min": t, "config_id": cid, "is_default": cid == self.default_id,
               "config": c, "default_config": DEFAULT_SIM, "limits": LIMITS,
               "built_utc": run["built_utc"], "build_s": run["build_s"], "pending": run["dirty"],
               "landings_admitted": len(run["admitted"]), "landings_eligible": sum(l["eligible"] for l in recent),
               "landings_total": len(recent), "landings": recent, "policies": {}}
        if run["built_utc"] is not None:
            out["sim_lag_s"] = round(now_epoch - run["built_utc"])
        for key, sim in run["sims"].items():
            out["policies"][key] = self._policy_view(sim, run["units"].get(key, {}), t)
        return out
