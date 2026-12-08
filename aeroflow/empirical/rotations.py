"""BTS leg loading and BOS rotation matching (provenance: legs HISTORICAL_OBSERVED, pairs INFERRED).

Source table: BTS "Reporting Carrier On-Time Performance (1987-present)", monthly prezipped
CSV from https://transtats.bts.gov/PREZIP/ (column names as in those files).

Time handling (extends aeroflow/data/bts/ingest.py)
---------------------------------------------------
All BTS clock fields (CRSDepTime, DepTime, WheelsOff, WheelsOn, ArrTime, CRSArrTime) are
local hhmm at the airport where the event happens; FlightDate is the scheduled departure
date at the origin; 2400 means midnight.
  * outbound (Origin=BOS) scheduled departure  = FlightDate + CRSDepTime            (BOS local)
  * inbound  (Dest=BOS)   scheduled arrival    = FlightDate + CRSArrTime, +1 day when
    CRSArrTime < CRSDepTime (crossed midnight). Valid for BOS because every origin is in
    BOS's zone or west of it except SJU (1 h ahead, flights far longer than 1 h).
  * an actual clock (DepTime/ArrTime) is placed on the calendar day that puts it nearest
    to its anchor = scheduled time + DepDelay/ArrDelay (handles after-midnight actuals and
    next-day departures). WheelsOn is anchored at ArrTime - TaxiIn, WheelsOff at
    DepTime + TaxiOut. Differences are taken in UTC (DST safe).

Rotation rule
-------------
Each BOS inbound arrival is paired with the SAME tail's immediately next scheduled leg in
the tail's leg sequence. When the national legs of BOS tails are supplied (`other_legs`),
that sequence includes flights elsewhere, so an unreported BOS departure followed by a
flight elsewhere is detected as `intervening_flight_elsewhere`. Sequence order uses
FlightDate + CRSDepTime at each leg's origin (local clock; a documented approximation for
legs in other time zones); it uses the ACTUAL departure (scheduled + DepDelay) when the leg
flew, because delays can reorder a tail's legs. Every inbound gets exactly one outcome, checked in this order:

  missing_tail, inbound_cancelled, inbound_diverted, no_next_leg,
  next_leg_is_another_bos_arrival, intervening_flight_elsewhere,
  outbound_cancelled, outbound_diverted, missing_actual_times,
  negative_ground, implausible_short_ground (< MIN_GROUND), long_stay (> MAX_GROUND),
  matched

Matched pairs are "likely operational turnarounds"; aircraft swaps are not observable.
"""
from __future__ import annotations

import io
import zipfile
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

AIRPORT = "BOS"
TZ = "America/New_York"
MIN_GROUND = 10.0      # minutes; shorter gate turns are treated as data errors
MAX_GROUND = 360.0     # minutes; longer = long_stay (parking / overnight), not a turn

KEEP_COLS = ["FlightDate", "Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
             "Origin", "Dest", "CRSDepTime", "DepTime", "DepDelay", "TaxiOut", "WheelsOff",
             "WheelsOn", "TaxiIn", "CRSArrTime", "ArrTime", "ArrDelay", "Cancelled", "Diverted",
             "CRSElapsedTime", "ActualElapsedTime", "Distance"]
OTHER_COLS = ["FlightDate", "Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
              "Origin", "Dest", "CRSDepTime", "DepDelay", "Cancelled", "Diverted"]

REASONS = ["missing_tail", "inbound_cancelled", "inbound_diverted", "no_next_leg",
           "next_leg_is_another_bos_arrival", "intervening_flight_elsewhere",
           "outbound_cancelled", "outbound_diverted", "missing_actual_times",
           "negative_ground", "implausible_short_ground", "long_stay"]


# ----------------------------------------------------------------------------- loading
def _clean_tail(s: pd.Series) -> pd.Series:
    t = s.astype("string").str.strip().str.upper()
    return t.mask(t.isin(["", "NAN", "<NA>", "NONE"]) | t.isna())


def read_month_zip(path: str, airport: str = AIRPORT) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Read one PREZIP month. Returns (legs touching `airport`, other legs of those tails)."""
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(name) as f:
            df = pd.read_csv(io.TextIOWrapper(f, encoding="latin-1"),
                             usecols=lambda c: c in KEEP_COLS, low_memory=False,
                             dtype={"Tail_Number": "string", "Origin": "string", "Dest": "string",
                                    "Reporting_Airline": "string"})
    df["Tail_Number"] = _clean_tail(df["Tail_Number"])
    touch = (df.Origin == airport) | (df.Dest == airport)
    bos = df[touch].copy()
    tails = set(bos.Tail_Number.dropna())
    other = df[~touch & df.Tail_Number.isin(tails)][OTHER_COLS].copy()
    return bos.reset_index(drop=True), other.reset_index(drop=True)


# ----------------------------------------------------------------------------- times
def hhmm_to_min(x: pd.Series) -> pd.Series:
    v = pd.to_numeric(x, errors="coerce")
    v = v.where(v != 2400, 0)
    return (v // 100) * 60 + (v % 100)


def resolve_clock(clock_min: pd.Series, anchor: pd.Series) -> pd.Series:
    """Place a local hhmm clock on the calendar day nearest to `anchor` (naive local)."""
    cand = anchor.dt.normalize() + pd.to_timedelta(clock_min, unit="m")
    diff = (cand - anchor).dt.total_seconds()
    cand = cand.where(~(diff > 12 * 3600), cand - pd.Timedelta(days=1))
    cand = cand.where(~(diff < -12 * 3600), cand + pd.Timedelta(days=1))
    return cand


def to_utc(naive: pd.Series, tz: str = TZ) -> pd.Series:
    return naive.dt.tz_localize(tz, ambiguous=np.zeros(len(naive), dtype=bool),
                                nonexistent="shift_forward").dt.tz_convert("UTC")


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _seq_key(date, crs_dep_min, dep_delay, cancelled):
    """Origin-local ACTUAL departure (scheduled + DepDelay) when flown, else scheduled.

    Actual order matters: a heavily delayed flight can be operated after a later-scheduled one.
    """
    d = pd.to_numeric(dep_delay, errors="coerce").where(cancelled == 0).fillna(0)
    return date + pd.to_timedelta(crs_dep_min + d, unit="m")


def prepare_legs(bos: pd.DataFrame, airport: str = AIRPORT) -> pd.DataFrame:
    """Add direction, local/UTC scheduled and actual times, and the sequence key."""
    df = bos.copy()
    df["FlightDate"] = pd.to_datetime(df["FlightDate"].astype(str).str.slice(0, 10), errors="coerce")
    df["Tail_Number"] = _clean_tail(df["Tail_Number"])
    df = df.drop_duplicates(["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline",
                             "Origin", "Dest", "CRSDepTime"]).reset_index(drop=True)
    for c in ["Cancelled", "Diverted"]:
        df[c] = _num(df[c]).fillna(0).astype(int)
    for c in ["DepDelay", "ArrDelay", "TaxiIn", "TaxiOut"]:
        df[c] = _num(df[c])
    df["direction"] = np.where(df.Origin == airport, "out", np.where(df.Dest == airport, "in", "other"))
    dep_m, arr_m = hhmm_to_min(df.CRSDepTime), hhmm_to_min(df.CRSArrTime)
    df["seq_key"] = _seq_key(df.FlightDate, dep_m, df.DepDelay, df.Cancelled)

    i = df.direction == "in"
    o = df.direction == "out"
    nat = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    sched_arr, act_arr, won = nat.copy(), nat.copy(), nat.copy()
    sched_dep, act_dep, woff = nat.copy(), nat.copy(), nat.copy()

    roll = pd.to_timedelta((arr_m < dep_m).astype(int), unit="D")
    sa = df.FlightDate + pd.to_timedelta(arr_m, unit="m") + roll
    a_anchor = sa + pd.to_timedelta(df.ArrDelay.fillna(0), unit="m")
    aa = resolve_clock(hhmm_to_min(df.ArrTime), a_anchor)
    w_anchor = aa - pd.to_timedelta(df.TaxiIn.fillna(0), unit="m")
    wo = resolve_clock(hhmm_to_min(df.WheelsOn), w_anchor.fillna(a_anchor))
    sched_arr[i], act_arr[i], won[i] = sa[i], aa[i], wo[i]

    sd = df.FlightDate + pd.to_timedelta(dep_m, unit="m")            # scheduled dep, origin local
    d_anchor = sd + pd.to_timedelta(df.DepDelay.fillna(0), unit="m")
    ad = resolve_clock(hhmm_to_min(df.DepTime), d_anchor)
    f_anchor = ad + pd.to_timedelta(df.TaxiOut.fillna(0), unit="m")
    wf = resolve_clock(hhmm_to_min(df.WheelsOff), f_anchor.fillna(d_anchor))
    sched_dep[o], act_dep[o], woff[o] = sd[o], ad[o], wf[o]

    df["sched_arr_local"], df["act_arr_local"], df["wheels_on_local"] = sched_arr, act_arr, won
    df["sched_dep_local"], df["act_dep_local"], df["wheels_off_local"] = sched_dep, act_dep, woff
    for c in ["sched_arr", "act_arr", "wheels_on", "sched_dep", "act_dep", "wheels_off"]:
        df[c + "_utc"] = to_utc(df[c + "_local"])
    return df


# ----------------------------------------------------------------------------- matching
def recent_arrival_counts(times_utc: pd.Series, all_arrivals_utc: pd.Series, window_min: float = 60) -> np.ndarray:
    """Number of BOS actual gate arrivals in [t - window, t) for each t (past only)."""
    ref = np.sort(all_arrivals_utc.dropna().astype("int64").to_numpy())
    t = times_utc.astype("int64").to_numpy()
    w = int(window_min * 60 * 1e9)
    out = np.searchsorted(ref, t, side="left") - np.searchsorted(ref, t - w, side="left")
    return np.where(times_utc.isna().to_numpy(), np.nan, out)


def match_rotations(legs: pd.DataFrame, other_legs: Optional[pd.DataFrame] = None,
                    airport: str = AIRPORT, min_ground: float = MIN_GROUND,
                    max_ground: float = MAX_GROUND) -> Tuple[pd.DataFrame, Dict[str, int], pd.Series]:
    """Pair inbound arrivals with the tail's next leg. `legs` = prepare_legs() output.

    Returns (matched rotations, exclusion counts by reason, outcome per inbound leg index).
    """
    legs = legs.reset_index(drop=True)
    inbound = legs.index[legs.direction == "in"]
    outcome = pd.Series("", index=inbound, dtype=object)

    seq = legs[["Tail_Number", "seq_key", "Origin", "Dest", "Cancelled", "Diverted"]].copy()
    seq["leg"] = legs.index
    if other_legs is not None and len(other_legs):
        ot = other_legs.copy()
        ot["FlightDate"] = pd.to_datetime(ot["FlightDate"].astype(str).str.slice(0, 10), errors="coerce")
        ot["Tail_Number"] = _clean_tail(ot["Tail_Number"])
        ot = ot[(ot.Origin != airport) & (ot.Dest != airport)]
        for c in ["Cancelled", "Diverted"]:
            ot[c] = _num(ot[c]).fillna(0).astype(int)
        dd = ot["DepDelay"] if "DepDelay" in ot else pd.Series(np.nan, index=ot.index)
        ot["seq_key"] = _seq_key(ot.FlightDate, hhmm_to_min(ot.CRSDepTime), dd, ot.Cancelled)
        ot["leg"] = -1
        seq = pd.concat([seq, ot[seq.columns]], ignore_index=True)
    seq = seq.dropna(subset=["Tail_Number", "seq_key"])
    for c in ["Tail_Number", "Origin", "Dest"]:
        seq[c] = seq[c].astype(object)
    seq = seq.sort_values(["Tail_Number", "seq_key", "leg"], kind="mergesort").reset_index(drop=True)
    same = (seq.Tail_Number.shift(-1) == seq.Tail_Number).fillna(False).astype(bool)
    nxt = seq.shift(-1)
    pos = pd.Series(seq.index, index=seq.leg)[lambda s: s.index >= 0]   # leg -> row in seq

    a = legs.loc[inbound]
    outcome[a.Tail_Number.isna()] = "missing_tail"
    m = outcome == ""
    outcome[m & (a.Cancelled == 1)] = "inbound_cancelled"
    m = outcome == ""
    outcome[m & (a.Diverted == 1)] = "inbound_diverted"

    rest = outcome.index[outcome == ""]
    r = pos.reindex(rest).to_numpy()
    has_next = same.to_numpy()[r]
    n = nxt.iloc[r].reset_index(drop=True)
    n.index = rest
    nn = pd.Series(np.where(has_next, "", "no_next_leg"), index=rest, dtype=object)
    free = nn == ""
    nn[free & (n.Origin != airport) & (n.Dest == airport)] = "next_leg_is_another_bos_arrival"
    free = nn == ""
    nn[free & (n.Origin != airport)] = "intervening_flight_elsewhere"
    free = nn == ""
    nn[free & (n.Cancelled == 1)] = "outbound_cancelled"
    free = nn == ""
    nn[free & (n.Diverted == 1)] = "outbound_diverted"
    outcome[rest] = nn

    cand = outcome.index[outcome == ""]
    dep_leg = n.loc[cand, "leg"].astype(int).to_numpy()
    A = legs.loc[cand].reset_index().rename(columns={"index": "in_leg"})
    D = legs.loc[dep_leg].reset_index(drop=True)
    gate = (D.act_dep_utc - A.act_arr_utc).dt.total_seconds() / 60
    o2 = pd.Series("", index=cand, dtype=object)
    o2[(A.act_arr_utc.isna() | D.act_dep_utc.isna()).to_numpy()] = "missing_actual_times"
    f = (o2 == "").to_numpy()
    o2[f & (gate < 0).to_numpy()] = "negative_ground"
    f = (o2 == "").to_numpy()
    o2[f & (gate < min_ground).to_numpy()] = "implausible_short_ground"
    f = (o2 == "").to_numpy()
    o2[f & (gate > max_ground).to_numpy()] = "long_stay"
    o2[o2 == ""] = "matched"
    outcome[cand] = o2

    arrivals_all = legs.loc[(legs.direction == "in") & (legs.Cancelled == 0) & (legs.Diverted == 0), "act_arr_utc"]
    keep = (o2 == "matched").to_numpy()
    A, D, gate = A[keep].reset_index(drop=True), D[keep].reset_index(drop=True), gate[keep].reset_index(drop=True)
    sdl = D.sched_dep_local
    rot = pd.DataFrame({
        "tail": A.Tail_Number, "carrier": D.Reporting_Airline, "in_carrier": A.Reporting_Airline,
        "in_flight": A.Reporting_Airline + A.Flight_Number_Reporting_Airline.astype(str),
        "out_flight": D.Reporting_Airline + D.Flight_Number_Reporting_Airline.astype(str),
        "origin": A.Origin, "dest": D.Dest,
        "in_sched_arr_local": A.sched_arr_local, "in_act_arr_local": A.act_arr_local,
        "out_sched_dep_local": sdl, "out_act_dep_local": D.act_dep_local,
        "in_act_arr_utc": A.act_arr_utc,
        "gate_ground_min": gate,
        "landing_to_takeoff_min": (D.wheels_off_utc - A.wheels_on_utc).dt.total_seconds() / 60,
        "sched_ground_min": (D.sched_dep_utc - A.sched_arr_utc).dt.total_seconds() / 60,
        "inbound_arr_delay_min": A.ArrDelay, "taxi_in_min": A.TaxiIn, "taxi_out_min": D.TaxiOut,
        "out_dep_delay_min": D.DepDelay,
        "sched_dep_hour": sdl.dt.hour, "dow": sdl.dt.dayofweek,
        "month": A.act_arr_local.dt.strftime("%Y-%m"),
    })
    rot["recent_arrivals"] = recent_arrival_counts(rot.in_act_arr_utc, arrivals_all)
    rot["provenance"] = "inferred_from_bts"
    counts = {k: int((outcome == k).sum()) for k in REASONS}
    return rot.sort_values("in_act_arr_utc").reset_index(drop=True), counts, outcome


# ----------------------------------------------------------------------------- summaries
QS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def quantiles(x: pd.Series) -> dict:
    x = pd.Series(x).dropna()
    if not len(x):
        return {"n": 0}
    d = {"n": int(len(x)), "mean": round(float(x.mean()), 1)}
    d.update({f"p{int(q * 100):02d}": round(float(x.quantile(q)), 1) for q in QS})
    return d


def histogram(x: pd.Series, width: float = 10, lo: float = 0, hi: float = MAX_GROUND) -> dict:
    x = pd.Series(x).dropna()
    edges = np.arange(lo, hi + width, width)
    c, _ = np.histogram(x.clip(lo, hi - 1e-9), bins=edges)
    return {"bin_width_min": width, "edges": edges.tolist(), "counts": c.astype(int).tolist(),
            "note": f"values outside [{lo},{hi}) clipped into the end bins"}


def distribution_summary(rot: pd.DataFrame, min_n: int = 100) -> dict:
    out = {}
    for col, label in [("gate_ground_min", "gate_ground_time"), ("landing_to_takeoff_min", "landing_to_takeoff")]:
        by_c = {c: quantiles(g[col]) for c, g in rot.groupby("carrier") if g[col].notna().sum() >= min_n}
        by_h = {int(h): quantiles(g[col]) for h, g in rot.groupby("sched_dep_hour") if g[col].notna().sum() >= 20}
        out[label] = {"overall": quantiles(rot[col]), "histogram": histogram(rot[col]),
                      "by_carrier": by_c, "by_sched_dep_hour": by_h}
    out["scheduled_ground_time"] = {"overall": quantiles(rot.sched_ground_min)}
    out["inbound_arrival_delay"] = {"overall": quantiles(rot.inbound_arr_delay_min)}
    out["outbound_departure_delay"] = {"overall": quantiles(rot.out_dep_delay_min),
                                       "D15_rate": round(float((rot.out_dep_delay_min >= 15).mean()), 4)}
    out["taxi_in"] = {"overall": quantiles(rot.taxi_in_min)}
    out["taxi_out"] = {"overall": quantiles(rot.taxi_out_min)}
    return out
