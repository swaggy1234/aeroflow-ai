"""BTS Reporting Carrier On-Time Performance ingestion (provenance: HISTORICAL_OBSERVED).

Download (manual, free): https://transtats.bts.gov/ONTIME/ -> "Reporting Carrier On-Time
Performance (1987-present)" -> select fields below, one month per file, save CSVs to
data/raw/bts/. Recommended start: 3-6 recent months involving BOS.

Fields used (BTS column names):
  FL_DATE, OP_UNIQUE_CARRIER, OP_CARRIER_FL_NUM, TAIL_NUM, ORIGIN, DEST,
  CRS_DEP_TIME, DEP_TIME, DEP_DELAY, TAXI_OUT, WHEELS_OFF,
  WHEELS_ON, TAXI_IN, CRS_ARR_TIME, ARR_TIME, ARR_DELAY,
  CANCELLED, DIVERTED, CRS_ELAPSED_TIME, ACTUAL_ELAPSED_TIME,
  CARRIER_DELAY, WEATHER_DELAY, NAS_DELAY, SECURITY_DELAY, LATE_AIRCRAFT_DELAY

Time handling. BTS times are local clock times (hhmm) at the airport where the event
happens; FL_DATE is the scheduled departure date at the origin. For the focal airport:
  * outbound scheduled gate departure = FL_DATE + CRS_DEP_TIME (focal local)
  * inbound scheduled gate arrival    = FL_DATE + CRS_ARR_TIME (focal local), plus one day
    when CRS_ARR_TIME < CRS_DEP_TIME (crossed midnight). This rule is valid for BOS
    because every BTS origin is in BOS's time zone or west of it, except SJU, which is at
    most one hour ahead while its flights to BOS take far longer than an hour. So an
    inbound local arrival clock earlier than its local departure clock implies a midnight
    crossing. Other focal airports need the elapsed-time + origin time-zone method (not
    implemented in MVP; normalize() refuses them).
  * actual times = scheduled + DEP_DELAY / ARR_DELAY minutes (robust to after-midnight
    actuals, unlike parsing DEP_TIME).
All times are stored in UTC; local display uses the airport time zone.

Note: DOT's cause-of-delay categories change for flights from Jan 1, 2027
(Federal Register 2026-18040, effective date delayed by 2026-21058). Delay-cause
columns before and after that date are not comparable. They are never model features.
"""
from __future__ import annotations

import glob
import os
from datetime import timedelta
from typing import Iterable, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

AIRPORT_TZ = {"BOS": "America/New_York"}

USECOLS = ["FL_DATE", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "TAIL_NUM", "ORIGIN", "DEST",
           "CRS_DEP_TIME", "DEP_TIME", "DEP_DELAY", "TAXI_OUT", "TAXI_IN", "CRS_ARR_TIME", "ARR_TIME",
           "ARR_DELAY", "CANCELLED", "DIVERTED", "CRS_ELAPSED_TIME", "ACTUAL_ELAPSED_TIME"]


def _hhmm_to_minutes(x: pd.Series) -> pd.Series:
    v = pd.to_numeric(x, errors="coerce")
    v = v.where(v != 2400, 0)               # BTS uses 2400 for midnight
    return (v // 100) * 60 + (v % 100)


def _local_to_utc(naive: pd.Series, tz: str) -> pd.Series:
    # ambiguous (DST fall-back hour) -> treat as standard time; nonexistent -> shift forward
    return naive.dt.tz_localize(ZoneInfo(tz), ambiguous=False, nonexistent="shift_forward").dt.tz_convert("UTC")


def load_raw(paths: Iterable[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        df = pd.read_csv(p, usecols=lambda c: c in USECOLS, low_memory=False)
        df["source_file"] = os.path.basename(p)
        frames.append(df)
    if not frames:
        raise FileNotFoundError("no BTS CSV files found")
    return pd.concat(frames, ignore_index=True)


def normalize(df: pd.DataFrame, airport: str = "BOS") -> pd.DataFrame:
    """Return focal-airport legs with UTC timestamps and provenance columns."""
    if airport not in AIRPORT_TZ:
        raise NotImplementedError(f"time-zone method for {airport} not implemented (see module docstring)")
    tz = AIRPORT_TZ[airport]
    df = df[(df.ORIGIN == airport) | (df.DEST == airport)].copy()
    df["FL_DATE"] = pd.to_datetime(df["FL_DATE"].astype(str).str.slice(0, 10), errors="coerce")
    df["TAIL_NUM"] = df["TAIL_NUM"].astype("string").str.strip().str.upper()
    df.loc[df["TAIL_NUM"].isin(["", "NAN", "<NA>"]), "TAIL_NUM"] = pd.NA
    df = df.drop_duplicates(["FL_DATE", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST"])

    dep_m = _hhmm_to_minutes(df.CRS_DEP_TIME)
    arr_m = _hhmm_to_minutes(df.CRS_ARR_TIME)
    out_mask = df.ORIGIN == airport
    in_mask = df.DEST == airport

    df["direction"] = np.where(out_mask, "out", "in")
    sched_local = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    sched_local[out_mask] = df.loc[out_mask, "FL_DATE"] + pd.to_timedelta(dep_m[out_mask], unit="m")
    roll = (arr_m < dep_m).astype(int)
    sched_local[in_mask] = (df.loc[in_mask, "FL_DATE"] + pd.to_timedelta(arr_m[in_mask], unit="m")
                            + pd.to_timedelta(roll[in_mask], unit="D"))
    df["sched_utc"] = _local_to_utc(sched_local, tz)
    delay = np.where(out_mask, df.DEP_DELAY, df.ARR_DELAY)
    df["delay_min"] = pd.to_numeric(delay, errors="coerce")
    df["actual_utc"] = df["sched_utc"] + pd.to_timedelta(df["delay_min"], unit="m")
    df.loc[(df.CANCELLED == 1) | (df.DIVERTED == 1), "actual_utc"] = pd.NaT
    df["provenance"] = "historical_observed"
    df["airport"] = airport
    return df.reset_index(drop=True)


def load_folder(folder: str = "data/raw/bts", airport: str = "BOS") -> pd.DataFrame:
    return normalize(load_raw(sorted(glob.glob(os.path.join(folder, "*.csv")))), airport)


def save(df: pd.DataFrame, path: str = "data/processed/bts_bos.parquet") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        df.to_parquet(path, index=False)
    except Exception:                       # pyarrow not installed -> CSV fallback
        path = path.replace(".parquet", ".csv")
        df.to_csv(path, index=False)
    return path
