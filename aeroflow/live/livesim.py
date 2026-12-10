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
from aeroflow.sim.taskgraph import CATEGORY_FACTOR, TASKS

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
BASE_RES = dict(DEFAULT_RESOURCES)                       # the original 8-gate pier's crews


def scaled(m: float) -> Dict[str, int]:
    return {k: max(1, int(round(v * m))) for k, v in BASE_RES.items()}


BUFFER_NARROW = (65, 95)
TRAVEL_PER_GATE = 0.3
TARGET_UTIL = 0.85
TYPICAL_DEMAND = 30.0       # passenger-airline arrivals per hour, roughly Logan's daytime rate (ADS-B count)


def _task_minutes(rtype: str) -> float:
    return sum(t.base_min for t in TASKS.values() if t.resource == rtype)


def _drive(gates: int, travel_per_gate: float) -> float:
    return 2 + travel_per_gate * gates / 3                     # mean drive between random gates


def size_terminal(rate: float, buffer=BUFFER_NARROW, travel_per_gate=TRAVEL_PER_GATE, util=TARGET_UTIL) -> dict:
    """Smallest terminal whose sustainable capacity (see sustainable_rate) is >= rate arrivals/h."""
    occ = sum(buffer) / 2 + 5
    gates = int(np.ceil(rate * occ / 60 / util))
    drive = _drive(gates, travel_per_gate)
    res = {}
    for r in RTYPES:
        n = sum(1 for t in TASKS.values() if t.resource == r)
        res[r] = max(1, int(np.ceil(rate * (_task_minutes(r) + n * drive) / 60 / util)))
    return {"gates": gates, "wide_gates": max(1, round(gates * 0.15)), "resources": res}


# Operating scenarios, fixed in advance from the capacity formula and never tuned to make either
# policy win (TYPICAL_DEMAND = 30 arrivals/h):
#  normal      : terminal sized for 115% of typical demand
#  congestion  : terminal sized for 70% of typical demand (demand above capacity). The demonstration
#                stream instead keeps the normal terminal and raises arrivals to 45/h
#  disruption  : normal terminal and traffic; half the baggage crews and fuel trucks and one in eight
#                tugs out of service for 2 h, starting 1 h into the simulated period
_NORMAL = size_terminal(TYPICAL_DEMAND * 1.15)
_SMALL = size_terminal(TYPICAL_DEMAND * 0.70)
SCENARIOS = {
    "normal": {"label": "Normal operations", **_NORMAL, "disruption": None, "demo_rate": 28},
    "congestion": {"label": "High congestion", **_SMALL, "disruption": None, "demo_rate": 45,
                   "demo_keeps_normal_terminal": True},
    "disruption": {"label": "Resource disruption", **_NORMAL,
                   "disruption": {"rtypes": {"baggage": 0.5, "fuel": 0.5, "tug": 0.125}, "start_h": 1.0, "dur_h": 2.0},
                   "demo_rate": 28},
}
SCENARIO_NOTES = {
    "normal": ("Terminal sized for 115% of typical traffic (30 arrivals/h). Little or no difference between "
               "the two methods is expected."),
    "congestion": ("Demand above capacity. With live arrivals the terminal is sized for only 70% of typical "
                   "traffic; the demonstration keeps the normal terminal and raises arrivals to 45 per hour."),
    "disruption": ("Normal terminal and traffic; half the baggage crews and fuel trucks and one in eight tugs "
                   "are out of service for 2 hours, starting 1 hour into the simulated period."),
}
DEFAULT_SIM = {"source": "live", "scenario": "normal", "gates": _NORMAL["gates"], "wide_gates": _NORMAL["wide_gates"],
               "resources": dict(_NORMAL["resources"]),
               "disruption": None, "admission": "all", "every_n": 4, "include": [], "exclude": [],
               "buffer_narrow": [65, 95], "buffer_wide": [110, 150], "window_h": 4, "travel_per_gate": 0.3,
               "demo_rate": 28, "demo_seed": 1, "recorded_day": ""}
LIMITS = {"gates": (1, 80), "resource": (1, 80), "every_n": (1, 20), "window_h": (1, 8), "buffer": (20, 300),
          "demo_rate": (5, 80)}
HEX = re.compile(r"^[0-9a-f]{6}$")
DEMO_TYPES = [("A320", 0.30), ("B738", 0.25), ("A321", 0.12), ("E75L", 0.15), ("B39M", 0.06), ("B789", 0.07), ("A333", 0.05)]
DEMO_AIRLINES = ["JBU", "DAL", "AAL", "UAL", "SWA", "RPA", "ASA", "NKS"]


def _clamp(v, lo, hi, default):
    try:
        return max(lo, min(hi, int(round(float(v)))))
    except (TypeError, ValueError):
        return default


def normalize_config(d: Optional[dict]) -> dict:
    """Validate a user-supplied terminal configuration; unknown keys are dropped, values clamped."""
    d = d if isinstance(d, dict) else {}
    D = DEFAULT_SIM
    c = {"source": d.get("source") if d.get("source") in ("live", "demo", "recorded") else D["source"],
         "scenario": d.get("scenario") if d.get("scenario") in (*SCENARIOS, "custom") else D["scenario"]}
    c["gates"] = _clamp(d.get("gates"), *LIMITS["gates"], D["gates"])
    c["wide_gates"] = _clamp(d.get("wide_gates"), 0, c["gates"], min(D["wide_gates"], c["gates"]))
    r = d.get("resources") if isinstance(d.get("resources"), dict) else {}
    c["resources"] = {k: _clamp(r.get(k), *LIMITS["resource"], D["resources"][k]) for k in RTYPES}
    dis = d.get("disruption")
    if isinstance(dis, dict) and isinstance(dis.get("rtypes"), dict):
        rt = {}
        for k, v in dis["rtypes"].items():
            try:
                if k in RTYPES and 0 < float(v) <= 1:
                    rt[k] = round(float(v), 3)
            except (TypeError, ValueError):
                pass
        try:
            st, du = max(0.0, min(8.0, float(dis.get("start_h", 1)))), max(0.25, min(8.0, float(dis.get("dur_h", 2))))
        except (TypeError, ValueError):
            st, du = 1.0, 2.0
        c["disruption"] = {"rtypes": rt, "start_h": st, "dur_h": du} if rt else None
    else:
        c["disruption"] = None
    c["admission"] = d.get("admission") if d.get("admission") in ("all", "capacity", "selected", "every_n") else D["admission"]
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
    c["demo_rate"] = _clamp(d.get("demo_rate"), *LIMITS["demo_rate"], D["demo_rate"])
    c["demo_seed"] = _clamp(d.get("demo_seed"), 1, 999, D["demo_seed"])
    day = str(d.get("recorded_day") or "")
    c["recorded_day"] = day if re.match(r"^\d{4}-\d{2}-\d{2}$", day) else ""
    if c["source"] == "live":
        c["disruption"] = None          # live = what really landed; disruptions belong to the replays
    return c


def scenario_config(name: str, source: str = "live", base: Optional[dict] = None) -> dict:
    """A complete configuration for one of the named operating scenarios."""
    sc = SCENARIOS[name]
    c = dict(base or DEFAULT_SIM)
    c.update(source=source, scenario=name, disruption=sc["disruption"], demo_rate=sc["demo_rate"])
    if source == "demo":
        c.update(window_h=3, admission="all", include=[], exclude=[])
    if source == "recorded":
        c.update(admission="all", include=[], exclude=[])
    keep_normal = source == "demo" and sc.get("demo_keeps_normal_terminal")
    t = SCENARIOS["normal"] if keep_normal else sc
    c.update(gates=t["gates"], wide_gates=t["wide_gates"], resources=dict(t["resources"]))
    return normalize_config(c)


def sustainable_rate(c: dict, util: float = TARGET_UTIL) -> dict:
    """Approximate arrivals per hour the simulated terminal can absorb without a growing queue.
    Gates: each aircraft holds a gate until its assumed departure (mean buffer + ~5 min push).
    Crews: units x 60 / (work minutes per narrow-body + a mean drive per task). An estimate for
    choosing a sample rate and sizing scenarios, not a guarantee."""
    occ = sum(c["buffer_narrow"]) / 2 + 5
    lim = {"gates": c["gates"] * 60 / occ}
    drive = _drive(c["gates"], c["travel_per_gate"])
    for r in RTYPES:
        n = sum(1 for t in TASKS.values() if t.resource == r)
        lim[r] = c["resources"][r] * 60 / (_task_minutes(r) + n * drive)
    binding = min(lim, key=lim.get)
    return {"per_hour": round(util * lim[binding], 1), "binding": binding,
            "limits": {k: round(v, 1) for k, v in lim.items()}, "target_utilisation": util,
            "gate_occupancy_min": round(occ, 1)}


RECORDED_TAXI_OUT = 15.0     # assumed minutes from pushback to takeoff, as in the history report


def load_recorded(tz) -> Dict[str, List[dict]]:
    """Real turnarounds from the ADS-B recordings, by local day: reports/history_results.json on the
    laptop, else the public snapshot docs/recorded_flights.json. Landing and takeoff times are
    INFERRED from real ADS-B; nothing else about these flights is known."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    flights = []
    for path in (os.path.join(root, "reports", "history_results.json"), os.path.join(root, "docs", "recorded_flights.json")):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            flights = d["flights"]
            break
        except (OSError, ValueError, KeyError):
            continue
    days: Dict[str, List[dict]] = {}
    for x in flights:
        try:
            day = datetime.fromtimestamp(x["landed_utc"], tz).strftime("%Y-%m-%d")
            days.setdefault(day, []).append({"icao24": x["icao24"], "callsign": x.get("callsign") or x["icao24"],
                                             "airline": x.get("airline", ""), "landed_utc": float(x["landed_utc"]),
                                             "took_off_utc": float(x["took_off_utc"]),
                                             "real_ground_min": float(x["real_ground_min"])})
        except (KeyError, TypeError, ValueError):
            continue
    return {k: sorted(v, key=lambda e: e["landed_utc"]) for k, v in days.items() if len(v) >= 40}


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
        self.started: Optional[float] = None    # when observation began (for arrival rates)
        self.max_runs = max_runs or int(os.environ.get("MAX_SIM_CONFIGS", 4))
        self.runs: "OrderedDict[str, dict]" = OrderedDict()
        self.lock = threading.Lock()
        self.recorded = load_recorded(self.tz)
        self.pinned = set()
        self.default_id = self.set_config(DEFAULT_SIM)
        self.pinned.add(self.default_id)
        if self.recorded:                                       # the real-day replay, built at startup
            self.pinned.add(self.set_config(scenario_config("normal", "recorded")))
        for k in SCENARIOS:                                    # the three demonstrations, kept warm
            self.pinned.add(self.set_config(scenario_config(k, "demo")))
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
                                  "admitted": [], "units": {}, "sampling": None, "t_range": None}
                pinned = getattr(self, "pinned", set())
                while len(self.runs) > self.max_runs + len(pinned):   # drop the least recently used custom run
                    old = next(k for k in self.runs if k not in pinned and k != cid)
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
        self.started = self.started or now_epoch

    def minutes(self, epoch: float) -> float:
        return (epoch - self.origin) / 60.0

    # ------------------------------------------------------------------ arrivals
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
                if r["cfg"]["source"] == "live":
                    r["dirty"] = True
        return True

    def demo_landings(self, c: dict) -> List[dict]:
        """Reproducible synthetic arrival stream (SYNTHETIC, not real aircraft): Poisson arrivals at
        demo_rate per hour for window_h hours from 07:00 on the simulation clock, fixed seed."""
        r = np.random.default_rng(1000 + c["demo_seed"])
        t0 = self.origin + 60 * 60
        end = t0 + c["window_h"] * 3600
        out, t, k = [], t0, 0
        codes, w = zip(*DEMO_TYPES)
        w = np.array(w) / sum(w)
        while True:
            t += float(r.exponential(3600 / c["demo_rate"]))
            if t > end:
                break
            al = DEMO_AIRLINES[int(r.integers(len(DEMO_AIRLINES)))]
            out.append({"kind": "landing", "icao24": f"{0xd00000 + k:06x}", "callsign": f"{al}{100 + k}",
                        "airline": "", "t_utc": t, "typecode": codes[int(r.choice(len(codes), p=w))],
                        "eligible": True, "eligibility": "synthetic demonstration aircraft", "synthetic": True,
                        "rng_t": t - self.origin})                # draws keyed by offset: identical every day
            k += 1
        return out

    def recorded_day(self, c: dict) -> Optional[str]:
        if not self.recorded:
            return None
        return c["recorded_day"] if c["recorded_day"] in self.recorded else max(self.recorded, key=lambda k: len(self.recorded[k]))

    def recorded_landings(self, c: dict) -> List[dict]:
        """A real recorded day replayed on the simulation clock (same time of day). Arrivals and
        each aircraft's real takeoff are OBSERVED/INFERRED; everything at the terminal is simulated."""
        day = self.recorded_day(c)
        if not day:
            return []
        d0 = datetime.strptime(day, "%Y-%m-%d").replace(hour=6, tzinfo=self.tz).timestamp()
        out = []
        for x in self.recorded[day]:
            off = x["landed_utc"] - d0
            out.append({"kind": "landing", "icao24": x["icao24"], "callsign": x["callsign"], "airline": x["airline"],
                        "t_utc": self.origin + off, "rng_t": off, "eligible": True,
                        "eligibility": f"real arrival recorded on {day}", "recorded": True,
                        "real_landed_utc": x["landed_utc"], "real_took_off_utc": x["took_off_utc"],
                        "real_ground_min": x["real_ground_min"],
                        "real_pushback_t": self.origin + (x["took_off_utc"] - d0) - RECORDED_TAXI_OUT * 60})
        return out

    def _observed_rate(self, c: dict, now_epoch: float) -> Optional[float]:
        start = max(now_epoch - c["window_h"] * 3600, self.started or now_epoch)
        hours = (now_epoch - start) / 3600
        n = sum(1 for l in self.landings if l["eligible"] and start <= l["t_utc"] <= now_epoch)
        return round(n / hours, 1) if hours >= 0.5 else None

    def admitted(self, c: dict, now_epoch: float):
        """(admitted landings, sampling info) under the configuration's arrival mode."""
        if c["source"] == "demo":
            pool, start, end = self.demo_landings(c), -1e18, 1e18
            rate = c["demo_rate"]
        elif c["source"] == "recorded":
            pool, start, end = self.recorded_landings(c), -1e18, 1e18
            hrs = (pool[-1]["t_utc"] - pool[0]["t_utc"]) / 3600 if len(pool) > 1 else 0
            rate = round(len(pool) / hrs, 1) if hrs > 0.5 else None
        else:
            pool, start, end = self.landings, now_epoch - c["window_h"] * 3600, now_epoch
            rate = self._observed_rate(c, now_epoch)
        cap = sustainable_rate(c)
        n_every = c["every_n"]
        if c["admission"] == "capacity":
            n_every = max(1, int(np.ceil(rate / cap["per_hour"]))) if rate and cap["per_hour"] > 0 else 1
        info = {"mode": c["admission"], "arrivals_per_hour": rate, "sustainable": cap,
                "one_in": n_every if c["admission"] in ("capacity", "every_n") else 1}
        out = []
        for ev in pool:
            if not ev["eligible"] or ev["t_utc"] < start or ev["t_utc"] > end:
                continue
            k = ev["icao24"]
            if c["admission"] == "selected" and k not in c["include"]:
                continue
            if c["admission"] in ("every_n", "capacity") and not sampled(k, n_every):
                continue
            if c["admission"] == "all" and k in c["exclude"]:
                continue
            out.append(ev)
        return sorted(out, key=lambda e: e["t_utc"]), info

    def _spec(self, i: int, ev: dict, c: Optional[dict] = None) -> AircraftSpec:
        c = c or DEFAULT_SIM
        kt = ev.get("rng_t", ev["t_utc"])
        r = _rng(ev["icao24"], int(kt // 60))
        tc = (ev.get("typecode") or self.types.get(ev["icao24"].lower(), "") or "").upper()
        cat = "wide" if tc in WIDE_TYPES else "narrow"
        seats = int(r.integers(250, 301)) if cat == "wide" else int(r.integers(140, 191))
        pax = int(round(seats * float(np.clip(r.beta(17, 3.2), 0.4, 1.0))))
        bags = int(round(pax * float(r.uniform(0.6, 1.1))))
        t_in = self.minutes(ev["t_utc"]) + self.cfg.taxi_in_min
        lo, hi = c["buffer_wide"] if cat == "wide" else c["buffer_narrow"]
        # Assumed schedule: the departure target is fixed relative to the aircraft's ARRIVAL at the
        # terminal, so time spent waiting for a gate eats into the buffer and shows up as delay.
        buffer = float(r.uniform(lo, hi))
        if ev.get("real_pushback_t") is not None:
            # real recorded day: the target is the time this aircraft REALLY pushed back
            # (observed takeoff - assumed taxi-out), so "late" means later than it really left
            buffer = max(5.0, self.minutes(ev["real_pushback_t"]) - t_in)
        hour = (6 * 60 + t_in) / 60.0 % 24
        durs = {t: true_duration(t, cat, pax, bags, hour, float(_rng(ev["icao24"], t, int(kt)).lognormal(-0.03, 0.25)))
                for t in TASKS}
        ev["type_code"], ev["category"] = tc or None, cat
        ev["category_basis"] = ("aircraft type from the feed" if ev.get("typecode") else
                                "aircraft database" if tc else "assumed narrow-body: type unknown")
        return AircraftSpec(i, ev["callsign"] or ev["icao24"], cat, seats, pax, bags, t_in, t_in + buffer, 0.0, durs)

    # ------------------------------------------------------------------ simulation
    def _period(self, c: dict, adm: List[dict], now_epoch: float):
        """(start, end) of the simulated period, in simulation minutes."""
        if c["source"] == "demo":
            t0 = self.minutes(self.origin + 3600)
            return t0, t0 + c["window_h"] * 60 + 150
        if c["source"] == "recorded":
            if not adm:
                return self.minutes(self.origin), self.minutes(self.origin) + 60
            return (self.minutes(adm[0]["t_utc"]) - 5,
                    max(self.minutes(e["real_pushback_t"]) for e in adm) + 90)
        return self.minutes(now_epoch - c["window_h"] * 3600), self.minutes(now_epoch)

    def _disruptions(self, c: dict, t0: float) -> List[dict]:
        d = c.get("disruption")
        if not d:
            return []
        s, e = t0 + 60 * d["start_h"], t0 + 60 * (d["start_h"] + d["dur_h"])
        return [{"kind": "unit_down", "rtype": r, "count": max(1, int(round(f * c["resources"][r]))), "start": s, "end": e}
                for r, f in d["rtypes"].items()]

    def _build(self, c: dict, now_epoch: float):
        adm, info = self.admitted(c, now_epoch)
        t_range = self._period(c, adm, now_epoch)
        if self.origin is None or not adm:
            return {}, adm, {}, info, t_range, []
        specs = [self._spec(i, dict(ev), c) for i, ev in enumerate(adm)]
        wide = list(range(min(c["wide_gates"], c["gates"])))
        dis = self._disruptions(c, t_range[0])
        sc = TerminalScenario("live", 0, specs, c["gates"], wide, dict(c["resources"]), dis, horizon=4 * 24 * 60.0,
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
        return sims, adm, units, info, t_range, dis

    def rebuild_run(self, cid: str, now_epoch: Optional[float] = None) -> None:
        now_epoch = time.time() if now_epoch is None else now_epoch
        with self.lock:
            run = self.runs.get(cid)
            if run is None:
                return
            run["dirty"] = False
            c = run["cfg"]
        t0 = time.time()
        sims, adm, units, info, t_range, dis = self._build(c, now_epoch)
        with self.lock:
            if cid in self.runs:
                self.runs[cid].update(sims=sims, admitted=adm, units=units, built_utc=now_epoch, sampling=info,
                                      t_range=t_range, disruptions=dis, build_s=round(time.time() - t0, 2))

    def rebuild_dirty(self, now_epoch: Optional[float] = None) -> int:
        with self.lock:
            ids = [k for k, r in self.runs.items() if r["dirty"]]
        for k in ids:
            self.rebuild_run(k, now_epoch)
        return len(ids)

    def mark_all_dirty(self, live_only: bool = False) -> None:
        with self.lock:
            for r in self.runs.values():
                if not live_only or r["cfg"]["source"] == "live":
                    r["dirty"] = True

    def rebuild(self, now_epoch: Optional[float] = None) -> None:
        """Rebuild every run now (tests, replay); the server uses rebuild_dirty in a worker thread."""
        self.mark_all_dirty()
        self.rebuild_dirty(now_epoch)

    # ------------------------------------------------------------------ views
    @staticmethod
    def _state(ts, t):
        if ts.end is not None and t >= ts.end: return "done"
        if ts.start is not None and t >= ts.start: return "work"
        if ts.assign_t is not None and t >= ts.assign_t: return "enroute"
        if ts.eligible_t is not None and t >= ts.eligible_t: return "wait"
        return "blocked"

    def _policy_view(self, sim, unit_tasks: dict, t: float, t0: float, dis: List[dict], adm=None) -> dict:
        """Everything as it stands at simulation minute t. Measures are computed over aircraft that
        have arrived by t, so they are meaningful long before anyone departs. Values after t
        (projected ready / pushback) are the simulation's own outcome, labelled as projections."""
        acs, queue, taxiing = [], [], []
        departed = ontime = waiting = late_now = 0
        delay_total = 0.0
        gate_wait, active, margin, buffers, dep_delay = [], [], [], [], []
        tasks_done = tasks_total = 0
        res_wait = {r: [] for r in RTYPES}
        real_g, sim_g, beat_real = [], [], 0
        for a in sim.ac.values():
            s = a.spec
            if s.arrival > t:
                taxiing.append({"flight": s.flight_id, "mins_to_block": round(s.arrival - t, 1)})
                continue
            buffers.append(s.sched_out - s.arrival)
            ib = a.in_block if a.in_block is not None and a.in_block <= t else None
            gate_wait.append((ib if ib is not None else t) - s.arrival)
            ready = a.ready_t is not None and a.ready_t <= t
            if ib is not None and ready:
                active.append(a.ready_t - a.in_block)
                margin.append(s.sched_out - a.ready_t)
            for n, ts in a.tasks.items():
                if n == "PUSH":
                    continue
                tasks_total += 1
                tasks_done += int(ts.end is not None and ts.end <= t)
                if ts.eligible_t is not None and ts.eligible_t <= t:
                    got = ts.assign_t if ts.assign_t is not None and ts.assign_t <= t else t
                    res_wait[TASKS[n].resource].append(got - ts.eligible_t)
            ev = adm[s.idx] if adm and s.idx < len(adm) else None
            if ev and ev.get("real_ground_min") is not None and self.minutes(ev["real_pushback_t"]) <= t:
                real_g.append(ev["real_ground_min"])        # it had really left by now
                if a.off_block is not None:
                    sim_g.append(a.off_block + RECORDED_TAXI_OUT - (s.arrival - self.cfg.taxi_in_min))
                if a.ready_t is not None:
                    beat_real += int(a.ready_t <= s.sched_out)      # ready by the time it really left
            if a.off_block is not None and a.off_block <= t:
                departed += 1
                d = max(0.0, a.off_block - s.sched_out)
                ontime += int(d < 15)
                delay_total += d
                dep_delay.append(d)
                continue
            if t > s.sched_out:
                delay_total += t - s.sched_out
                late_now += 1
            if ib is None:
                queue.append({"flight": s.flight_id, "wait_min": round(t - s.arrival, 1), "category": s.category,
                              "sched_out_min": s.sched_out})
                continue
            st = [self._state(a.tasks[n], t) for n in TASK_ORDER]
            waiting += st.count("wait")
            acs.append({"flight": s.flight_id, "gate": a.gate, "category": s.category, "arrival_min": s.arrival,
                        "in_block_min": a.in_block, "sched_out_min": s.sched_out,
                        "ready": ready, "late": t >= s.sched_out, "tasks": st, "done": st.count("done"),
                        "proj_ready_min": a.ready_t, "proj_off_block_min": a.off_block,
                        "real": bool(ev and ev.get("real_ground_min") is not None)})
        # utilisation: busy (driving + working) unit-minutes / available unit-minutes since t0
        util, busy_now, units = {}, 0, []
        span = max(1e-6, t - t0)
        down = {r: 0.0 for r in RTYPES}
        for d in dis:
            down[d["rtype"]] += d["count"] * max(0.0, min(t, d["end"]) - max(t0, d["start"]))
        busy_by = {r: 0.0 for r in RTYPES}
        n_by = {r: 0 for r in RTYPES}
        for u in sim.units.values():
            n_by[u.rtype] += 1
            L = unit_tasks.get(u.uid, [])
            for a0, st0, en0, g in L:
                lo, hi = max(a0, t0), min(en0 if en0 is not None else t, t)
                if hi > lo:
                    busy_by[u.rtype] += hi - lo
            cur = [x for x in L if x[0] <= t]
            if not cur:
                units.append({"uid": u.uid, "rtype": u.rtype, "mode": "idle", "pos": None}); continue
            a0, st0, en0, g = cur[-1]
            prev = cur[-2][3] if len(cur) > 1 else None
            if st0 is None or t < st0:
                units.append({"uid": u.uid, "rtype": u.rtype, "mode": "enroute", "pos": prev, "to": g,
                              "frac": 0 if st0 is None else (t - a0) / max(0.01, st0 - a0)}); busy_now += 1
            elif en0 is None or t < en0:
                units.append({"uid": u.uid, "rtype": u.rtype, "mode": "work", "pos": g}); busy_now += 1
            else:
                units.append({"uid": u.uid, "rtype": u.rtype, "mode": "idle", "pos": g})
        for r in RTYPES:
            avail = n_by[r] * span - down[r]
            util[r] = round(busy_by[r] / avail, 3) if avail > 0 and t > t0 else None
        taxiing.sort(key=lambda x: x["mins_to_block"])
        queue.sort(key=lambda x: -x["wait_min"])
        acs.sort(key=lambda x: x["gate"])
        mean = lambda v: round(float(np.mean(v)), 1) if v else None
        rw_all = [x for v in res_wait.values() for x in v]
        return {"aircraft": acs, "queue": queue[:60], "taxiing": taxiing, "units": units,
                "counters": {"admitted": len(sim.ac), "arrived": len(buffers), "departed": departed, "on_time": ontime,
                             "holding": len(queue), "waiting_tasks": waiting, "late_now": late_now,
                             "delay_so_far_min": round(delay_total),
                             "delay_departed_min": round(sum(dep_delay)),
                             "delay_on_ground_min": round(delay_total) - round(sum(dep_delay)),
                             "gate_wait_mean_min": mean(gate_wait), "active_turn_mean_min": mean(active),
                             "ready_margin_mean_min": mean(margin), "ready_count": len(margin),
                             "buffer_mean_min": mean(buffers), "dep_delay_mean_min": mean(dep_delay),
                             "tasks_done": tasks_done, "tasks_total": tasks_total,
                             "resource_wait_mean_min": mean(rw_all),
                             "resource_wait_by_type": {r: mean(v) for r, v in res_wait.items()},
                             "utilisation": util, "units_busy": busy_now, "units_total": len(sim.units),
                             "real_ground_median_min": round(float(np.median(real_g)), 1) if real_g else None,
                             "sim_ground_median_min": round(float(np.median(sim_g)), 1) if sim_g else None,
                             "real_compared": len(real_g), "out_by_real_time": beat_real,
                             # kept for older pages
                             "ready_mean_min": mean(active)}}

    def snapshot(self, now_epoch: float, cid: Optional[str] = None, at_min: Optional[float] = None) -> dict:
        if self.origin is None:
            return {"ready": False}
        cid = self.touch(cid)
        with self.lock:
            run = dict(self.runs[cid])
            landings = list(self.landings)
        c = run["cfg"]
        t_range = run["t_range"] or self._period(c, [], now_epoch)
        live_t = self.minutes(now_epoch)
        if at_min is None:
            t = live_t if c["source"] == "live" else t_range[0] + 90
            t = min(t, t_range[1]) if c["source"] != "live" else t
        else:
            t = max(t_range[0], min(float(at_min), t_range[1] if c["source"] != "live" else live_t))
        adm_ids = {(e["icao24"], e["t_utc"]) for e in run["admitted"]}
        if c["source"] in ("demo", "recorded"):
            recent = [{"icao24": l["icao24"], "callsign": l["callsign"], "airline": l.get("airline", ""), "t_utc": l["t_utc"],
                       "eligible": True, "eligibility": l["eligibility"], "admitted": (l["icao24"], l["t_utc"]) in adm_ids,
                       "synthetic": c["source"] == "demo", "real_ground_min": l.get("real_ground_min")}
                      for l in run["admitted"]][-200:]
        else:
            start = now_epoch - c["window_h"] * 3600
            recent = [{"icao24": l["icao24"], "callsign": l.get("callsign"), "airline": l.get("airline", ""),
                       "t_utc": l["t_utc"], "eligible": l["eligible"], "eligibility": l["eligibility"],
                       "admitted": (l["icao24"], l["t_utc"]) in adm_ids, "on_ground_at_start": bool(l.get("on_ground_at_start"))}
                      for l in landings if l["t_utc"] >= start][-200:]
        out = {"ready": True, "t_min": t, "live_t_min": live_t, "t_range": list(t_range), "config_id": cid,
               "is_default": cid == self.default_id, "config": c, "default_config": DEFAULT_SIM,
               "scenarios": {k: {"label": v["label"], "note": SCENARIO_NOTES[k]} for k, v in SCENARIOS.items()},
               "limits": LIMITS, "recorded_days": {k: len(v) for k, v in sorted(self.recorded.items())},
               "recorded_day": self.recorded_day(c) if c["source"] == "recorded" else None,
               "built_utc": run["built_utc"], "build_s": run["build_s"], "pending": run["dirty"],
               "sampling": run["sampling"], "disruptions": run.get("disruptions") or [],
               "landings_admitted": len(run["admitted"]), "landings_eligible": sum(l["eligible"] for l in recent),
               "landings_total": len(recent), "landings": recent, "policies": {}}
        if run["built_utc"] is not None:
            out["sim_lag_s"] = round(now_epoch - run["built_utc"])
        for key, sim in run["sims"].items():
            out["policies"][key] = self._policy_view(sim, run["units"].get(key, {}), t, t_range[0],
                                                     run.get("disruptions") or [], run["admitted"])
        return out
