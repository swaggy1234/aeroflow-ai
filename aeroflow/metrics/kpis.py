"""KPI definitions. Identical for every policy; never redefined between runs.

turnaround_min      off-block minus in-block (gate arrival), minutes
gate_wait_min       in-block minus arrival at the ramp (waiting for a gate, engines on)
dep_delay_min       off-block minus scheduled departure (signed)
on_time             dep_delay_min < 15  (BTS convention: departed < 15 min after schedule)
total_delay_min     sum of max(0, dep_delay_min)
backlog(t)          tasks eligible but not yet assigned a unit, from the event log
recovery_min        after the last disruption ends: minutes until the gate queue is empty
                    AND backlog <= 1  (explicit threshold, same for all policies)
propagated_est_min  sum of max(0, dep_delay - 15): crude estimate of delay passed to the
                    next leg assuming a 15-minute downstream buffer (USER_ASSUMPTION)
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from aeroflow.sim.taskgraph import PUSH, TASKS
from .costs import CostParams

DOWNSTREAM_BUFFER = 15.0


def backlog_series(event_log: List[dict]):
    waiting, queue = set(), set()
    out = []
    for e in event_log:
        k = e["type"]
        if k == "TASK_ELIGIBLE" and e["task"] != PUSH:
            waiting.add((e["ac"], e["task"]))
        elif k == "ASSIGN" and e["task"] != PUSH:
            waiting.discard((e["ac"], e["task"]))
        elif k == "ARRIVE":
            queue.add(e["ac"])
        elif k == "IN_BLOCK":
            queue.discard(e["ac"])
        out.append((e["t"], len(waiting), len(queue)))
    return out


def compute(sim, cost: CostParams = None) -> Dict[str, float]:
    cost = cost or CostParams()
    rows = []
    for a in sim.ac.values():
        s = a.spec
        done = a.off_block is not None
        dep_delay = (a.off_block - s.sched_out) if done else np.nan
        rows.append({
            "ac": s.idx, "category": s.category,
            "turnaround": (a.off_block - a.in_block) if done else np.nan,
            "gate_wait": (a.in_block - s.arrival) if a.in_block is not None else np.nan,
            "dep_delay": dep_delay,
            "inbound_delay": s.inbound_delay,
            "sched_ground": s.sched_out - s.sched_in,
        })
    dd = np.array([r["dep_delay"] for r in rows])
    ta = np.array([r["turnaround"] for r in rows])
    gw = np.array([r["gate_wait"] for r in rows])
    pos = np.clip(dd, 0, None)
    gate_cost = sum(max(0.0, r["dep_delay"]) * cost.gate_delay_per_min(r["category"]) for r in rows)
    taxi_cost = sum(r["gate_wait"] * cost.taxi_wait_per_min(r["category"]) for r in rows)
    travel = sum(e.get("travel", 0.0) for e in sim.event_log if e["type"] == "ASSIGN")
    gse_cost = travel * cost.gse_cost_per_travel_min

    bl = backlog_series(sim.event_log)
    peak_backlog = max((b for _, b, _ in bl), default=0)
    ends = [d["end"] for d in sim.sc.disruptions]
    recovery = np.nan
    if ends:
        t_end = max(ends)
        for t, b, q in bl:
            if t >= t_end and b <= 1 and q == 0:
                recovery = t - t_end
                break

    makespan = sim.t
    util = {}
    for rtype in sim.sc.resources:
        us = [u for u in sim.units.values() if u.rtype == rtype]
        avail = sum(makespan - sim.unit_down_time[u.uid] for u in us)
        util[f"util_{rtype}"] = sum(u.busy_time for u in us) / avail if avail > 0 else np.nan
    waits = [ts.wait for a in sim.ac.values() for n, ts in a.tasks.items() if n != PUSH and ts.wait is not None]
    first_in = min(a.in_block for a in sim.ac.values() if a.in_block is not None)
    last_off = max(a.off_block for a in sim.ac.values() if a.off_block is not None)

    out = {
        "n_flights": len(rows),
        "completed": int(np.sum(~np.isnan(dd))),
        "mean_turnaround": float(np.nanmean(ta)),
        "median_turnaround": float(np.nanmedian(ta)),
        "max_turnaround": float(np.nanmax(ta)),
        "mean_dep_delay": float(np.nanmean(dd)),
        "total_delay_min": float(np.nansum(pos)),
        "on_time_pct": float(np.nanmean(dd < 15) * 100),
        "n_delayed_15": int(np.nansum(dd >= 15)),
        "mean_gate_wait": float(np.nanmean(gw)),
        "task_wait_total": float(np.sum(waits)),
        "peak_backlog": int(peak_backlog),
        "recovery_min": float(recovery),
        "propagated_est_min": float(np.nansum(np.clip(dd - DOWNSTREAM_BUFFER, 0, None))),
        "aircraft_per_hour": len(rows) / max(1e-9, (last_off - first_in) / 60.0),
        "gate_delay_cost": float(gate_cost),
        "taxi_wait_cost": float(taxi_cost),
        "gse_cost": float(gse_cost),
        "n_decisions": len(sim.decisions),
    }
    out["total_cost"] = out["gate_delay_cost"] + out["taxi_wait_cost"] + out["gse_cost"]
    out.update(util)
    return out


def per_flight(sim) -> List[dict]:
    res = []
    for a in sim.ac.values():
        s = a.spec
        res.append({"flight": s.flight_id, "category": s.category, "gate": a.gate,
                    "sched_in": s.sched_in, "arrival": s.arrival, "in_block": a.in_block,
                    "ready": a.ready_t, "sched_out": s.sched_out, "off_block": a.off_block,
                    "dep_delay": None if a.off_block is None else a.off_block - s.sched_out})
    return res
