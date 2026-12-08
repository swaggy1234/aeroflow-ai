"""Simulated pier fed by real landings.

A fixed 1-in-N sample of real aircraft that ADS-B shows landing at the airport
(chosen by hashing the aircraft's ICAO24 address) is handed to an 8-gate
simulated pier. From that moment everything is SIMULATED: in-block time
(landing + assumed taxi-in), gate, scheduled departure (assumed, because no
schedule feed is connected), passengers, bags, task durations and crews.
Both policies see identical simulated draws; the simulation is re-run whenever
a new sampled landing arrives and shown at the current clock.
"""
from __future__ import annotations

import csv
import hashlib
import os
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


class LiveSim:
    def __init__(self, cfg, train: bool = True):
        self.cfg = cfg
        self.tz = ZoneInfo(cfg.tz)
        self.cost = CostParams()
        self.types = load_types(cfg.aircraft_db_csv)
        self.landings: List[dict] = []
        self.origin: Optional[float] = None    # epoch seconds of the 06:00 local origin
        self.sims: Dict[str, object] = {}
        self.ml = None
        if train:
            self.ml = load_or_train_estimator()

    def set_origin(self, now_epoch: float) -> None:
        local = datetime.fromtimestamp(now_epoch, self.tz)
        o = local.replace(hour=6, minute=0, second=0, microsecond=0)
        if local < o:
            o -= timedelta(days=1)
        self.origin = o.timestamp()

    def minutes(self, epoch: float) -> float:
        return (epoch - self.origin) / 60.0

    def add_landing(self, ev: dict) -> bool:
        if not ev.get("sampled") or any(l["icao24"] == ev["icao24"] and abs(l["t_utc"] - ev["t_utc"]) < 1800
                                        for l in self.landings):
            return False
        self.landings.append(dict(ev))
        self.rebuild()
        return True

    def _spec(self, i: int, ev: dict) -> AircraftSpec:
        r = _rng(ev["icao24"], int(ev["t_utc"] // 60))
        tc = self.types.get(ev["icao24"].lower(), "")
        cat = "wide" if tc in WIDE_TYPES else "narrow"
        seats = int(r.integers(250, 301)) if cat == "wide" else int(r.integers(140, 191))
        pax = int(round(seats * float(np.clip(r.beta(17, 3.2), 0.4, 1.0))))
        bags = int(round(pax * float(r.uniform(0.6, 1.1))))
        t_in = self.minutes(ev["t_utc"]) + self.cfg.taxi_in_min
        buffer = float(r.uniform(110, 150)) if cat == "wide" else float(r.uniform(65, 95))  # assumed schedule
        hour = (6 * 60 + t_in) / 60.0 % 24
        durs = {t: true_duration(t, cat, pax, bags, hour, float(_rng(ev["icao24"], t, int(ev["t_utc"])).lognormal(-0.03, 0.25)))
                for t in TASKS}
        ev["type_code"], ev["category"], ev["category_basis"] = tc or None, cat, ("aircraft database" if tc else "assumed narrow-body: type unknown")
        return AircraftSpec(i, ev["callsign"] or ev["icao24"], cat, seats, pax, bags, t_in, t_in + buffer, 0.0, durs)

    def rebuild(self) -> None:
        if self.origin is None or not self.landings:
            self.sims = {}
            return
        specs = [self._spec(i, ev) for i, ev in enumerate(sorted(self.landings, key=lambda e: e["t_utc"]))]
        sc = Scenario("live", 0, specs, 8, [0, 1], dict(DEFAULT_RESOURCES), [], horizon=4 * 24 * 60.0)
        pols = {"fcfs": FCFSPolicy()}
        if self.ml is not None:
            pols["ai"] = RollingOptPolicy(self.ml, self.cost, horizon=5.0, alpha=1.0, name="4_opt_ml_predictions")
        self.sims = {k: simulate(sc, p) for k, p in pols.items()}

    @staticmethod
    def _state(ts, t):
        if ts.end is not None and t >= ts.end: return "done"
        if ts.start is not None and t >= ts.start: return "work"
        if ts.assign_t is not None and t >= ts.assign_t: return "enroute"
        if ts.eligible_t is not None and t >= ts.eligible_t: return "wait"
        return "blocked"

    def snapshot(self, now_epoch: float) -> dict:
        if self.origin is None:
            return {"ready": False}
        t = self.minutes(now_epoch)
        out = {"ready": True, "t_min": t, "landings_sampled": len(self.landings),
               "sample_one_in": self.cfg.sample_one_in, "policies": {}}
        for key, sim in self.sims.items():
            acs, queue = [], []
            departed = ontime = waiting = 0
            delay = 0.0
            taxiing = []
            for a in sim.ac.values():
                s = a.spec
                if s.arrival > t:
                    taxiing.append({"flight": s.flight_id, "mins_to_block": round(s.arrival - t, 1)})
                    continue
                if a.off_block is not None and a.off_block <= t:
                    departed += 1
                    ontime += int(a.off_block - s.sched_out < 15)
                    delay += max(0.0, a.off_block - s.sched_out)
                    continue
                if t > s.sched_out:
                    delay += t - s.sched_out
                if a.in_block is None or a.in_block > t:
                    queue.append(s.flight_id)
                    continue
                st = [self._state(a.tasks[n], t) for n in TASK_ORDER]
                waiting += st.count("wait")
                acs.append({"flight": s.flight_id, "gate": a.gate, "category": s.category,
                            "in_block_min": a.in_block, "sched_out_min": s.sched_out,
                            "ready": a.ready_t is not None and a.ready_t <= t,
                            "late": t >= s.sched_out, "tasks": st,
                            "pred_off_block_min": a.off_block})
            units = []
            for u in sim.units.values():
                L = sorted([(ts.assign_t, ts.start, ts.end, sim.ac[i].gate)
                            for i, a in sim.ac.items() for n, ts in a.tasks.items()
                            if ts.unit == u.uid and ts.assign_t is not None], key=lambda x: x[0])
                cur = [x for x in L if x[0] <= t]
                if not cur:
                    units.append({"uid": u.uid, "rtype": u.rtype, "mode": "idle", "pos": None}); continue
                a0, st0, en0, g = cur[-1]
                prev = cur[-2][3] if len(cur) > 1 else None
                if st0 is None or t < st0:
                    units.append({"uid": u.uid, "rtype": u.rtype, "mode": "enroute", "pos": prev, "to": g,
                                  "frac": 0 if st0 is None else (t - a0) / max(0.01, st0 - a0)})
                elif en0 is None or t < en0:
                    units.append({"uid": u.uid, "rtype": u.rtype, "mode": "work", "pos": g})
                else:
                    units.append({"uid": u.uid, "rtype": u.rtype, "mode": "idle", "pos": g})
            taxiing.sort(key=lambda x: x["mins_to_block"])
            out["policies"][key] = {"aircraft": acs, "queue": queue, "taxiing": taxiing, "units": units,
                                    "counters": {"departed": departed, "on_time": ontime, "waiting_tasks": waiting,
                                                 "delay_so_far_min": round(delay)}}
        out["landings"] = [{k: v for k, v in l.items()} for l in self.landings[-30:]]
        return out
