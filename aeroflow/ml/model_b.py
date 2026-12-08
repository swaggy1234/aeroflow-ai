"""Model B - ground task duration prediction (SYNTHETIC DATA).

No public task-level dataset exists, so Model B is trained on durations drawn
by the simulated world (aeroflow.sim.scenario.true_duration). Its accuracy shows
the pipeline works and how much a covariate-aware estimate helps *inside this
simulator*. It is not evidence of accuracy on real airline data.

Training uses calibration seeds; evaluation uses disjoint evaluation seeds.
Features are limited to information known before a task starts (aircraft
category, booked passengers, bag estimate, scheduled hour, scheduled buffer).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from aeroflow.sim.scenario import generate
from aeroflow.sim.taskgraph import TASKS, PUSH

TASK_LIST = [t for t in TASKS if t != PUSH]
FEATURES = ["wide", "pax", "bags", "hour", "sched_buffer"] + [f"t_{t}" for t in TASK_LIST]


def _row(spec, task: str) -> List[float]:
    f = spec.features(task)
    return [f["wide"], f["pax"], f["bags"], f["hour"], f["sched_buffer"]] + [1.0 if task == t else 0.0 for t in TASK_LIST]


def dataset(seeds: Iterable[int], **gen_kw) -> Tuple[np.ndarray, np.ndarray, List[tuple]]:
    X, y, keys = [], [], []
    for sd in seeds:
        sc = generate("calib", sd, **gen_kw)
        for a in sc.aircraft:
            for t in TASK_LIST:
                X.append(_row(a, t))
                y.append(a.actual_durations[t])
                keys.append((a.category, t))
    return np.array(X), np.array(y), keys


class MLEstimator:
    name = "ml"

    def __init__(self):
        self.model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                   random_state=0)
        self.lo = HistGradientBoostingRegressor(loss="quantile", quantile=0.1, max_iter=200, random_state=0)
        self.hi = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, max_iter=200, random_state=0)
        self.cv = 0.25
        self._cache: Dict[tuple, float] = {}

    def fit(self, X, y):
        ly = np.log(y)
        self.model.fit(X, ly)
        self.lo.fit(X, y)
        self.hi.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        return np.exp(self.model.predict(X))

    def interval(self, X):
        return self.lo.predict(X), self.hi.predict(X)

    def est(self, spec, task: str, now: float = 0.0) -> float:
        if task == PUSH:
            return TASKS[task].base_min
        k = (spec.idx, spec.sched_in, spec.pax, spec.bags, task)
        if k not in self._cache:
            self._cache[k] = float(self.predict(np.array([_row(spec, task)]))[0])
        return self._cache[k]


def standard_means(X, y, keys) -> Dict[tuple, float]:
    """'Historical average task duration' by (category, task): the conventional estimate."""
    acc: Dict[tuple, List[float]] = {}
    for k, v in zip(keys, y):
        acc.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


class HistoricalMeanEstimator:
    """Conventional estimator: mean observed duration per task and aircraft category."""
    name = "standard"

    def __init__(self, means: Dict[tuple, float], cv: float = 0.25):
        self.means, self.cv = means, cv

    def est(self, spec, task: str, now: float = 0.0) -> float:
        if task == PUSH:
            return TASKS[task].base_min
        return self.means[(spec.category, task)]


def path_cv(estimator, seeds: Iterable[int], **gen_kw) -> float:
    """CV of the summed critical-chain error (DEPLANE->CLEAN->BOARD), from held-out residuals."""
    errs, lens = [], []
    for sd in seeds:
        sc = generate("cv", sd, **gen_kw)
        for a in sc.aircraft:
            chain = ["DEPLANE", "CLEAN", "BOARD"]
            true = sum(a.actual_durations[t] for t in chain)
            pred = sum(estimator.est(a, t) for t in chain)
            errs.append(true - pred)
            lens.append(pred)
    return float(np.std(errs) / np.mean(lens))


def evaluate(estimators: dict, X, y, keys) -> Dict[str, Dict[str, float]]:
    out = {}
    for name, est in estimators.items():
        if isinstance(est, HistoricalMeanEstimator):
            pred = np.array([est.means[k] for k in keys])
        else:
            pred = est.predict(X)
        err = pred - y
        out[name] = {"MAE_min": float(np.mean(np.abs(err))),
                     "RMSE_min": float(np.sqrt(np.mean(err ** 2))),
                     "MedAE_min": float(np.median(np.abs(err))),
                     "bias_min": float(np.mean(err)),
                     "n": int(len(y))}
    return out
