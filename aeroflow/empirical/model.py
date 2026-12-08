"""Leakage-safe turnaround / departure-delay models on BTS BOS rotations.

Prediction moment: the inbound aircraft has just reached the BOS gate. Features use only
what is known then:
  inbound arrival delay, scheduled ground buffer (CRS dep - CRS arr), slack = buffer -
  inbound delay, scheduled departure hour (BOS local), day of week (0 = Monday, of the
  scheduled departure), carrier, number of BOS actual gate arrivals in the prior 60 min,
  and carrier / hour historical statistics computed ONLY on the training months.
Never used: outbound actual times, DepDelay, TaxiOut, WheelsOff, delay-cause fields, or
anything observed after the prediction moment (see FORBIDDEN, asserted in tests).

Targets: gate ground time (min), outbound departure delay (min), P(dep delay >= 15 min).
Split: chronological by month (train = all but last two, validation = second last,
test = last). Hyper-parameters and the "best" model are chosen on validation; every
reported metric is on the TEST month only.
"""
from __future__ import annotations

import os
import pickle
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# OpenMP/BLAS multi-threading is pathologically slow on this laptop under load (HGB 300 rows:
# 0.1 s single-threaded vs 24 s with 8 threads), so model fitting/prediction runs single-threaded.
N_THREADS = 1

MODEL_PATH = os.path.join("data", "bts", "models.pkl")

BASE_INPUTS = ["carrier", "sched_dep_hour", "dow", "inbound_arr_delay_min", "sched_ground_min",
               "recent_arrivals"]
NUMERIC_FEATURES = ["inbound_arr_delay_min", "sched_ground_min", "slack_min", "sched_dep_hour",
                    "dow", "recent_arrivals", "carrier_med_ground", "carrier_med_dep_delay",
                    "carrier_d15_rate", "carrier_p10_ground", "hour_med_ground", "hour_d15_rate"]
FORBIDDEN = {"DepTime", "DepDelay", "DepDelayMinutes", "DepDel15", "TaxiOut", "WheelsOff",
             "WheelsOn", "ArrTime", "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay",
             "LateAircraftDelay", "out_dep_delay_min", "out_act_dep_local", "taxi_out_min",
             "gate_ground_min", "landing_to_takeoff_min", "ActualElapsedTime"}
TARGETS = {"gate_ground_min": "regression", "out_dep_delay_min": "regression", "dep_d15": "classification"}


# ----------------------------------------------------------------------------- split
def chronological_split(rot: pd.DataFrame, month_col: str = "month"):
    months = sorted(rot[month_col].dropna().unique())
    if len(months) < 3:
        raise ValueError(f"need >= 3 months for train/val/test, got {months}")
    tr, va, te = months[:-2], months[-2], months[-1]
    return (rot[rot[month_col].isin(tr)].copy(), rot[rot[month_col] == va].copy(),
            rot[rot[month_col] == te].copy(), {"train": list(tr), "validation": [va], "test": [te]})


# ----------------------------------------------------------------------------- features
class FeatureBuilder:
    """Training-period statistics + design matrix. Fit on training rows only."""

    def fit(self, train: pd.DataFrame) -> "FeatureBuilder":
        d15 = (train.out_dep_delay_min >= 15).astype(float)
        g = train.assign(d15=d15)
        self.glob = {"med_ground": float(g.gate_ground_min.median()),
                     "med_dep_delay": float(g.out_dep_delay_min.median()),
                     "d15_rate": float(d15.mean()), "p10_ground": float(g.gate_ground_min.quantile(.1))}
        c = g.groupby("carrier")
        self.carrier = pd.DataFrame({"carrier_med_ground": c.gate_ground_min.median(),
                                     "carrier_med_dep_delay": c.out_dep_delay_min.median(),
                                     "carrier_d15_rate": c.d15.mean(),
                                     "carrier_p10_ground": c.gate_ground_min.quantile(.1),
                                     "n": c.size()})
        h = g.groupby("sched_dep_hour")
        self.hour = pd.DataFrame({"hour_med_ground": h.gate_ground_min.median(), "hour_d15_rate": h.d15.mean()})
        self.carriers: List[str] = sorted(self.carrier.index[self.carrier.n >= 30])
        return self

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[BASE_INPUTS].copy()
        x["slack_min"] = x.sched_ground_min - x.inbound_arr_delay_min
        x = x.join(self.carrier.drop(columns="n"), on="carrier")
        x = x.join(self.hour, on="sched_dep_hour")
        fill = {"carrier_med_ground": self.glob["med_ground"], "carrier_med_dep_delay": self.glob["med_dep_delay"],
                "carrier_d15_rate": self.glob["d15_rate"], "carrier_p10_ground": self.glob["p10_ground"],
                "hour_med_ground": self.glob["med_ground"], "hour_d15_rate": self.glob["d15_rate"]}
        x = x.fillna(fill)
        x["recent_arrivals"] = x.recent_arrivals.fillna(0)
        for c in self.carriers:
            x[f"carrier_{c}"] = (x.carrier == c).astype(float)
        return x

    @property
    def feature_names(self) -> List[str]:
        return NUMERIC_FEATURES + [f"carrier_{c}" for c in self.carriers]

    def matrix(self, df: pd.DataFrame) -> np.ndarray:
        return self.frame(df)[self.feature_names].to_numpy(dtype=float)


def clean_for_model(rot: pd.DataFrame) -> pd.DataFrame:
    need = BASE_INPUTS + ["gate_ground_min", "out_dep_delay_min", "month"]
    r = rot.dropna(subset=need).copy()
    r["dep_d15"] = (r.out_dep_delay_min >= 15).astype(int)
    return r


# ----------------------------------------------------------------------------- predictors
class Predictor:
    """Pickle-able wrapper: FeatureBuilder state + estimator (or a baseline rule)."""

    def __init__(self, name: str, target: str, fb: FeatureBuilder, est=None, rule: Optional[str] = None,
                 params: Optional[dict] = None):
        self.name, self.target, self.fb, self.est, self.rule, self.params = name, target, fb, est, rule, params or {}

    def fit(self, df: pd.DataFrame):
        if self.est is not None:
            with threadpool_limits(N_THREADS):
                self.est.fit(self.fb.matrix(df), df[self.target].to_numpy())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.rule is not None:
            f = self.fb.frame(df)
            if self.rule == "carrier_median":
                col = {"gate_ground_min": "carrier_med_ground", "out_dep_delay_min": "carrier_med_dep_delay",
                       "dep_d15": "carrier_d15_rate"}[self.target]
                return f[col].to_numpy(float)
            # schedule-buffer propagation with a carrier minimum turn (training p10 ground):
            # dep_delay = max(0, inbound_delay - (buffer - min_turn)); ground follows.
            dep = np.maximum(0.0, f.inbound_arr_delay_min - (f.sched_ground_min - f.carrier_p10_ground))
            if self.target == "out_dep_delay_min":
                return dep.to_numpy(float)
            if self.target == "dep_d15":                 # hard 0/1 rule (Brier = error rate)
                return (dep >= 15).astype(float).to_numpy()
            return (f.sched_ground_min + dep - f.inbound_arr_delay_min).to_numpy(float)
        X = self.fb.matrix(df)
        with threadpool_limits(N_THREADS):
            if TARGETS[self.target] == "classification":
                return self.est.predict_proba(X)[:, 1]
            return self.est.predict(X)


def _candidates(target: str, seed: int = 0):
    """(family, params, estimator factory) grids; light tuning only."""
    if TARGETS[target] == "regression":
        yield from (("linear", {"alpha": a}, lambda a=a: make_pipeline(StandardScaler(), Ridge(alpha=a)))
                    for a in [0.1, 10.0, 1000.0])
        yield from (("random_forest", {"min_samples_leaf": m},
                     lambda m=m: RandomForestRegressor(n_estimators=200, min_samples_leaf=m, max_features=0.5,
                                                       n_jobs=-1, random_state=seed)) for m in [5, 20, 60])
        yield from (("hist_gradient_boosting", {"learning_rate": lr, "max_leaf_nodes": ln, "loss": loss},
                     lambda lr=lr, ln=ln, loss=loss: HistGradientBoostingRegressor(
                         learning_rate=lr, max_leaf_nodes=ln, loss=loss, max_iter=300, random_state=seed))
                    for lr in [0.05, 0.1] for ln in [15, 31] for loss in ["squared_error", "absolute_error"])
    else:
        yield from (("logistic", {"C": c}, lambda c=c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000)))
                    for c in [0.01, 0.1, 1.0])
        yield from (("random_forest", {"min_samples_leaf": m},
                     lambda m=m: RandomForestClassifier(n_estimators=200, min_samples_leaf=m, max_features=0.5,
                                                        n_jobs=-1, random_state=seed)) for m in [5, 20, 60])
        yield from (("hist_gradient_boosting", {"learning_rate": lr, "max_leaf_nodes": ln},
                     lambda lr=lr, ln=ln: HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=ln,
                                                                         max_iter=300, random_state=seed))
                    for lr in [0.05, 0.1] for ln in [15, 31])


# ----------------------------------------------------------------------------- metrics
def regression_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ae = np.abs(e)
    return {"n": int(len(y)), "MAE": float(ae.mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "median_AE": float(np.median(ae)), "bias_mean_error": float(e.mean()),
            "abs_error_quantiles": {f"p{q}": float(np.percentile(ae, q)) for q in (50, 75, 90, 95)},
            "signed_error_quantiles": {f"p{q}": float(np.percentile(e, q)) for q in (5, 25, 50, 75, 95)}}


def calibration_table(y, p, bins: int = 10) -> List[dict]:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        rows.append({"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": int(m.sum()),
                     "mean_predicted": float(p[m].mean()) if m.any() else None,
                     "observed_rate": float(y[m].mean()) if m.any() else None})
    return rows


def classification_metrics(y, p, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y, int), np.clip(np.asarray(p, float), 0, 1)
    yh = (p >= threshold).astype(int)
    tp, fp, fn = int(((yh == 1) & (y == 1)).sum()), int(((yh == 1) & (y == 0)).sum()), int(((yh == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    eps = 1e-12
    cal = calibration_table(y, p)
    ece = sum(r["n"] * abs(r["mean_predicted"] - r["observed_rate"]) for r in cal if r["n"]) / max(len(y), 1)
    return {"n": int(len(y)), "base_rate": float(y.mean()), "threshold": threshold,
            "precision": prec, "recall": rec, "F1": f1, "predicted_positive_rate": float(yh.mean()),
            "brier": float(((p - y) ** 2).mean()),
            "brier_climatology": float(((y.mean() - y) ** 2).mean()),
            "log_loss": float(-(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).mean()),
            "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
            "expected_calibration_error": float(ece), "calibration_table": cal}


def _score(target, y, p) -> float:
    return regression_metrics(y, p)["MAE"] if TARGETS[target] == "regression" else float(((p - y) ** 2).mean())


# ----------------------------------------------------------------------------- training
def train_and_evaluate(rot: pd.DataFrame, seed: int = 0, log=print) -> dict:
    r = clean_for_model(rot)
    train, val, test, months = chronological_split(r)
    fb = FeatureBuilder().fit(train)
    assert not (set(fb.feature_names) & FORBIDDEN), "leakage: forbidden feature"
    res = {"split": months, "n": {"train": len(train), "validation": len(val), "test": len(test)},
           "features": fb.feature_names, "forbidden_never_used": sorted(FORBIDDEN),
           "selection": "hyper-parameters and best model chosen on validation (MAE / Brier); metrics on test only",
           "targets": {}}
    best: Dict[str, Predictor] = {}
    for target, kind in TARGETS.items():
        ytr, yva, yte = train[target].to_numpy(), val[target].to_numpy(), test[target].to_numpy()
        models: Dict[str, dict] = {}
        rules = ["carrier_median", "schedule_buffer_propagation"]
        cand: Dict[str, Predictor] = {}
        for rule in rules:
            cand["baseline_" + rule] = Predictor("baseline_" + rule, target, fb, rule=rule)
            models["baseline_" + rule] = {"val_score": _score(target, yva, cand["baseline_" + rule].predict(val))}
        fam_best: Dict[str, tuple] = {}
        for fam, params, make in _candidates(target, seed):
            pr = Predictor(fam, target, fb, est=make(), params=params).fit(train)
            s = _score(target, yva, pr.predict(val))
            log(f"  {target:18s} {fam:24s} {params} val={s:.4f}")
            if fam not in fam_best or s < fam_best[fam][0]:
                fam_best[fam] = (s, pr)
        for fam, (s, pr) in fam_best.items():
            cand[fam] = pr
            models[fam] = {"val_score": s, "params": pr.params}
        for name, pr in cand.items():
            p = pr.predict(test)
            models[name]["test"] = regression_metrics(yte, p) if kind == "regression" else classification_metrics(yte, p)
        best_name = min(models, key=lambda k: models[k]["val_score"])
        best[target] = cand[best_name]
        if kind == "regression":
            ref = min((k for k in models if k.startswith("baseline")), key=lambda k: models[k]["test"]["MAE"])
            imp = 1 - models[best_name]["test"]["MAE"] / models[ref]["test"]["MAE"]
        else:
            ref = min((k for k in models if k.startswith("baseline")), key=lambda k: models[k]["test"]["brier"])
            imp = 1 - models[best_name]["test"]["brier"] / models[ref]["test"]["brier"]
        res["targets"][target] = {"kind": kind, "val_metric": "MAE" if kind == "regression" else "brier",
                                  "best_model": best_name, "best_baseline_on_test": ref,
                                  "relative_improvement_vs_best_baseline": float(imp), "models": models}
    res["_best"] = best
    return res


def save_models(best: Dict[str, Predictor], meta: dict, path: str = MODEL_PATH) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"models": best, "meta": meta}, f)
    return path


_CACHE: Dict[str, dict] = {}


def predict_for_arrival(carrier: str, sched_dep_hour: int, dow: int, inbound_delay_min: float,
                        sched_buffer_min: float, recent_arrivals: float, path: str = MODEL_PATH) -> Optional[dict]:
    """Predict for an aircraft that has just reached the BOS gate. dow: 0 = Monday.

    Returns {"gate_ground_min", "dep_delay_min", "p_dep_delay_15", "models": {...}} or None
    when no trained model file exists (run `python -m aeroflow.empirical.run` first).
    """
    if not os.path.exists(path):
        return None
    mt = os.path.getmtime(path)
    if path not in _CACHE or _CACHE[path]["mtime"] != mt:
        with open(path, "rb") as f:
            _CACHE[path] = {"mtime": mt, "obj": pickle.load(f)}
    m = _CACHE[path]["obj"]["models"]
    row = pd.DataFrame([{"carrier": str(carrier).upper(), "sched_dep_hour": int(sched_dep_hour), "dow": int(dow),
                         "inbound_arr_delay_min": float(inbound_delay_min),
                         "sched_ground_min": float(sched_buffer_min), "recent_arrivals": float(recent_arrivals)}])
    return {"gate_ground_min": float(m["gate_ground_min"].predict(row)[0]),
            "dep_delay_min": float(m["out_dep_delay_min"].predict(row)[0]),
            "p_dep_delay_15": float(np.clip(m["dep_d15"].predict(row)[0], 0, 1)),
            "models": {k: v.name for k, v in m.items()},
            "provenance": "model trained on BTS on-time data (historical_observed)"}
