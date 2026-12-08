"""Synthetic scenario generation (provenance: SIMULATED / USER_ASSUMPTION).

Common random numbers: every stochastic quantity is drawn from an RNG keyed by
(seed, aircraft index, task name), never from a shared stream. Different
policies therefore see *identical* arrivals and task durations regardless of
the order in which events happen. All distributions here are placeholders to
be calibrated against BTS (inbound delay, scheduled ground time) and against
airport planning documents (task durations).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .taskgraph import CATEGORY_FACTOR, TASKS


def _rng(*keys) -> np.random.Generator:
    h = hashlib.sha256("|".join(map(str, keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


@dataclass
class AircraftSpec:
    idx: int
    flight_id: str
    category: str              # "narrow" | "wide"
    seats: int
    pax: int                   # booked passengers: known to planners before arrival
    bags: int
    sched_in: float            # minutes from scenario start
    sched_out: float
    inbound_delay: float       # minutes, realised (unknown to policies before arrival)
    actual_durations: Dict[str, float]  # realised task durations (hidden from policies)

    @property
    def arrival(self) -> float:
        return self.sched_in + self.inbound_delay

    def features(self, task: str) -> Dict[str, float]:
        """Information legitimately available at decision time (no realised durations)."""
        hour = (6 * 60 + self.sched_in) / 60.0 % 24  # scenario starts 06:00 local
        return {
            "task": task,
            "wide": 1.0 if self.category == "wide" else 0.0,
            "pax": float(self.pax),
            "bags": float(self.bags),
            "hour": hour,
            "sched_buffer": self.sched_out - self.sched_in,
        }


@dataclass
class Scenario:
    name: str
    seed: int
    aircraft: List[AircraftSpec]
    n_gates: int
    wide_gates: List[int]
    resources: Dict[str, int]
    disruptions: List[dict] = field(default_factory=list)
    horizon: float = 24 * 60.0

    def travel_time(self, from_pos: Optional[int], to_gate: int) -> float:
        """Placeholder ramp travel model: 2 min + 1 min per gate of distance; depot at -1."""
        a = -1 if from_pos is None else from_pos
        return 2.0 + 1.0 * abs(a - to_gate)


DEFAULT_RESOURCES = {"boarding": 4, "baggage": 4, "cleaning": 3, "catering": 2,
                     "fuel": 2, "inspection": 2, "tug": 2}


def true_duration(task: str, category: str, pax: int, bags: int, hour: float, noise: float) -> float:
    """The simulated world's duration model (hidden from the policies)."""
    t = TASKS[task]
    d = t.base_min * CATEGORY_FACTOR[category]
    ref_pax = 160 if category == "narrow" else 280
    if t.driver == "pax":
        d *= (pax / ref_pax) ** 0.8
    elif t.driver == "bags":
        d *= (bags / (0.8 * ref_pax)) ** 0.9
    if hour >= 21 or hour < 6:      # night shift slower (assumption)
        d *= 1.15
    if 7 <= hour < 9:               # morning peak congestion (assumption)
        d *= 1.10
    return max(1.0, d * noise)


def generate(name: str = "routine", seed: int = 0, n_aircraft: int = 16, window_min: float = 240.0,
             n_gates: int = 8, wide_gates=(0, 1), resources: Optional[Dict[str, int]] = None,
             wide_share: float = 0.15, disruptions: Optional[List[dict]] = None,
             weather: Optional[dict] = None, buffer_offset: float = 0.0) -> Scenario:
    resources = dict(resources or DEFAULT_RESOURCES)
    acs: List[AircraftSpec] = []
    for i in range(n_aircraft):
        r = _rng(seed, i, "flight")
        wide = r.random() < wide_share
        cat = "wide" if wide else "narrow"
        seats = int(r.integers(250, 301)) if wide else int(r.integers(150, 191))
        pax = int(round(seats * float(np.clip(r.beta(17, 3.2), 0.4, 1.0))))
        bags = int(round(pax * float(r.uniform(0.6, 1.1))))
        sched_in = float(r.uniform(0, window_min))
        # scheduled ground time: placeholder range + calibrated offset (Phase 2 replaces the
        # range with the empirical BTS distribution of scheduled ground time at BOS)
        buffer = (float(r.uniform(100, 140)) if wide else float(r.uniform(50, 80))) + buffer_offset
        if r.random() < 0.65:
            delay = float(r.normal(-4, 6))
        else:
            delay = float(r.exponential(25))
        if weather and weather["start"] <= sched_in <= weather["end"]:
            # weather holds inbound flights, releasing them in a cluster
            delay = max(delay, weather["end"] - sched_in) + float(r.uniform(0, weather.get("spread", 20)))
        hour = (6 * 60 + sched_in) / 60.0 % 24
        durs = {}
        for t in TASKS:
            noise = float(_rng(seed, i, t, "dur").lognormal(mean=-0.03, sigma=0.25))
            durs[t] = true_duration(t, cat, pax, bags, hour, noise)
        acs.append(AircraftSpec(i, f"SIM{100 + i}", cat, seats, pax, bags,
                                sched_in, sched_in + buffer, delay, durs))
    return Scenario(name, seed, acs, n_gates, list(wide_gates), resources, list(disruptions or []))


# --- Named scenarios (A–E of the brief). Times in minutes from 06:00. ---------
def named(name: str, seed: int, **kw) -> Scenario:
    if name == "routine":
        return generate("routine", seed, **kw)
    if name == "high_congestion":
        return generate("high_congestion", seed, n_aircraft=kw.pop("n_aircraft", 24), **kw)
    if name == "crew_shortage":
        d = [{"kind": "unit_down", "rtype": "cleaning", "count": 1, "start": 60, "end": 180},
             {"kind": "unit_down", "rtype": "baggage", "count": 1, "start": 60, "end": 180}]
        return generate("crew_shortage", seed, disruptions=d, **kw)
    if name == "equipment_failure":
        d = [{"kind": "unit_down", "rtype": "fuel", "count": 1, "start": 45, "end": 165}]
        return generate("equipment_failure", seed, disruptions=d, **kw)
    if name == "weather":
        return generate("weather", seed, weather={"start": 60, "end": 120, "spread": 20}, **kw)
    if name == "ground_stop":
        d = [{"kind": "restriction", "start": 90, "end": 150}]
        return generate("ground_stop", seed, disruptions=d, **kw)
    raise KeyError(name)


SCENARIOS = ("routine", "high_congestion", "crew_shortage", "equipment_failure", "weather", "ground_stop")
