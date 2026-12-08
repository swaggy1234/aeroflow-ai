"""Calibrate the simulated world so the CONVENTIONAL baseline matches an observed target.

Calibrated parameter: an offset to scheduled ground time (the quantity BTS lets us
measure). Target: departure on-time rate (< 15 min) of the FCFS baseline under
routine operations, on calibration seeds only.

PLACEHOLDER TARGET: 0.78 is an approximate U.S.-typical departure on-time rate,
NOT a verified Boston Logan figure. Replace it with the D15 rate measured from the
team's BTS extract (aeroflow.data.bts.rotations.summary) before reporting results.
"""
from __future__ import annotations

import numpy as np

from aeroflow.metrics import kpis
from aeroflow.metrics.costs import CostParams
from aeroflow.sim.engine import simulate
from aeroflow.sim.policies import FCFSPolicy
from aeroflow.sim.scenario import generate

PLACEHOLDER_TARGET_OTP = 0.78


def baseline_otp(offset: float, seeds) -> float:
    c = CostParams()
    v = [kpis.compute(simulate(generate("routine", sd, buffer_offset=offset), FCFSPolicy()), c)["on_time_pct"]
         for sd in seeds]
    return float(np.mean(v)) / 100.0


def calibrate_offset(target: float = PLACEHOLDER_TARGET_OTP, seeds=range(1300, 1340),
                     lo: float = 0.0, hi: float = 60.0, iters: int = 12) -> dict:
    for _ in range(iters):
        mid = (lo + hi) / 2
        if baseline_otp(mid, seeds) < target:
            lo = mid
        else:
            hi = mid
    off = (lo + hi) / 2
    return {"buffer_offset_min": off, "baseline_otp": baseline_otp(off, seeds), "target": target,
            "target_is_placeholder": True, "calibration_seeds": [min(seeds), max(seeds)]}


if __name__ == "__main__":
    print(calibrate_offset())
