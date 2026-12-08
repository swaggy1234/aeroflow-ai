"""Historical aircraft turnaround reconstruction from BTS (provenance: INFERRED).

A candidate turnaround pairs an inbound leg (DEST = airport) with the next event for
the same tail number, accepted only if that next event is an outbound leg (ORIGIN =
airport) that departs after the inbound arrives.

    observed_ground_min  = actual outbound gate-out  - actual inbound gate-in
    scheduled_ground_min = scheduled outbound gate-out - scheduled inbound gate-in

Exclusion reasons (each pair gets exactly one, checked in this order):
  missing_tail            tail number absent
  inbound_cancelled_or_diverted
  next_is_inbound         the tail's next recorded event is another arrival: the outbound
                          leg is missing (international, non-reporting carrier, or data gap)
  no_next_departure       no later record for that tail in the extract
  outbound_cancelled_or_diverted
  negative_ground         outbound actual before inbound actual (impossible)
  sched_ground_too_short  scheduled ground < MIN_SCHED (likely data error / swap)
  long_parking            scheduled ground > MAX_SCHED (overnight or planned parking; not an
                          operational turn)
  missing_actuals
Accepted pairs are "likely operational turnarounds", not proof of continuous ground work.
Aircraft swaps are not observable in BTS; a swap shows up as next_is_inbound or as an
unusually long ground time and is excluded by the rules above, not repaired.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

MIN_SCHED = 20.0
MAX_SCHED = 180.0


def reconstruct(legs: pd.DataFrame, min_sched: float = MIN_SCHED, max_sched: float = MAX_SCHED
                ) -> Tuple[pd.DataFrame, Dict[str, int]]:
    legs = legs.copy()
    legs["event_utc"] = legs["sched_utc"]
    legs = legs.sort_values(["TAIL_NUM", "event_utc", "direction"]).reset_index(drop=True)
    inbound = legs[legs.direction == "in"]
    reasons: Dict[str, int] = {}
    accepted = []

    def reject(r):
        reasons[r] = reasons.get(r, 0) + 1

    by_tail = {t: g for t, g in legs.dropna(subset=["TAIL_NUM"]).groupby("TAIL_NUM")}
    reasons["missing_tail"] = int(inbound.TAIL_NUM.isna().sum())
    for tail, g in by_tail.items():
        g = g.reset_index(drop=True)
        for i in g.index[g.direction == "in"]:
            a = g.loc[i]
            if a.CANCELLED == 1 or a.DIVERTED == 1:
                reject("inbound_cancelled_or_diverted"); continue
            if i + 1 >= len(g):
                reject("no_next_departure"); continue
            d = g.loc[i + 1]
            if d.direction == "in":
                reject("next_is_inbound"); continue
            if d.CANCELLED == 1 or d.DIVERTED == 1:
                reject("outbound_cancelled_or_diverted"); continue
            sched = (d.sched_utc - a.sched_utc).total_seconds() / 60
            if pd.isna(a.actual_utc) or pd.isna(d.actual_utc):
                reject("missing_actuals"); continue
            obs = (d.actual_utc - a.actual_utc).total_seconds() / 60
            if obs < 0:
                reject("negative_ground"); continue
            if sched < min_sched:
                reject("sched_ground_too_short"); continue
            if sched > max_sched:
                reject("long_parking"); continue
            accepted.append({
                "tail": tail, "carrier": d.OP_UNIQUE_CARRIER,
                "in_flight": f"{a.OP_UNIQUE_CARRIER}{a.OP_CARRIER_FL_NUM}",
                "out_flight": f"{d.OP_UNIQUE_CARRIER}{d.OP_CARRIER_FL_NUM}",
                "origin": a.ORIGIN, "dest": d.DEST,
                "sched_in_utc": a.sched_utc, "actual_in_utc": a.actual_utc,
                "sched_out_utc": d.sched_utc, "actual_out_utc": d.actual_utc,
                "inbound_delay_min": a.delay_min, "outbound_delay_min": d.delay_min,
                "scheduled_ground_min": sched, "observed_ground_min": obs,
                "taxi_in_min": a.TAXI_IN, "taxi_out_min": d.TAXI_OUT,
                "provenance": "inferred",
            })
    rot = pd.DataFrame(accepted)
    reasons = {k: v for k, v in reasons.items() if v}
    return rot, reasons


def summary(rot: pd.DataFrame, reasons: Dict[str, int], n_source: int, airport_tz: str = "America/New_York") -> dict:
    out = {"source_flight_records": int(n_source), "matched_rotations": int(len(rot)),
           "excluded": int(sum(reasons.values())), "exclusion_reasons": reasons}
    if len(rot):
        g = rot.observed_ground_min
        out["observed_ground_min"] = {q: float(g.quantile(v)) for q, v in
                                      [("p10", .1), ("p25", .25), ("median", .5), ("p75", .75), ("p90", .9)]}
        out["departure_D15_rate"] = float((rot.outbound_delay_min >= 15).mean())
        out["by_carrier_median_ground"] = rot.groupby("carrier").observed_ground_min.median().round(1).to_dict()
        hours = rot.sched_out_utc.dt.tz_convert(airport_tz).dt.hour
        out["by_hour_median_ground"] = rot.groupby(hours).observed_ground_min.median().round(1).to_dict()
        # inbound vs outbound delay relationship (association, not causation)
        ok = rot[["inbound_delay_min", "outbound_delay_min"]].dropna()
        out["corr_inbound_outbound_delay"] = float(ok.corr().iloc[0, 1]) if len(ok) > 2 else None
        slope = np.polyfit(ok.inbound_delay_min, ok.outbound_delay_min, 1)[0] if len(ok) > 2 else None
        out["slope_outbound_on_inbound_delay"] = float(slope) if slope is not None else None
    return out
