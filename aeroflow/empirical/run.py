"""CLI: BTS download (cached) -> BOS rotations -> models -> JSON reports.

    ~/anaconda3/bin/python -m aeroflow.empirical.run [--months 6] [--skip-download]

Writes reports/empirical_results.json (full), docs/empirical.json (website summary),
data/bts/bos_legs.parquet, data/bts/bos_tail_other_legs.parquet, data/bts/rotations.parquet
and data/bts/models.pkl. data/ and reports/ are git-ignored.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import time
import urllib.error
import urllib.request
import zipfile

import pandas as pd

from . import model as M
from . import rotations as R

URL = "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip"
RAW = os.path.join("data", "bts", "raw")
OUT = os.path.join("data", "bts")
SOURCE = {"name": "U.S. DOT Bureau of Transportation Statistics (BTS), Reporting Carrier On-Time "
                  "Performance (1987-present)",
          "url": "https://www.transtats.bts.gov/Tables.asp?QO_VQ=EFD",
          "download_url_pattern": URL.format(y="{YEAR}", m="{MONTH}"),
          "provenance": "historical_observed flight records; rotations inferred by tail number",
          "time_basis": "BTS local clock times at BOS (America/New_York); differences in UTC"}


def _exists(y, m) -> bool:
    req = urllib.request.Request(URL.format(y=y, m=m), method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 200 and int(r.headers.get("Content-Length", 0)) > 1_000_000
    except (urllib.error.URLError, OSError):
        return False


def latest_months(n: int, start=(2026, 12), stop=(2025, 1)):
    """Latest n consecutive available months, searching back from `start`."""
    y, m, found = start[0], start[1], []
    while (y, m) >= stop:
        if _exists(y, m) or os.path.exists(_zip_path(y, m)):
            found.append((y, m))
            if len(found) == n:
                break
        elif found:
            break                                   # keep the run consecutive
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    return sorted(found)


def _zip_path(y, m):
    return os.path.join(RAW, f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip")


def _zip_ok(p) -> bool:
    try:
        with zipfile.ZipFile(p) as z:
            return any(n.lower().endswith(".csv") for n in z.namelist()) and z.testzip() is None
    except (zipfile.BadZipFile, OSError):
        return False


def download(y, m, log=print, retries=6) -> str:
    """Download one month (skip if a valid zip is cached); resumes partial files, checks length + CRC."""
    p = _zip_path(y, m)
    if os.path.exists(p) and _zip_ok(p):
        log(f"cached {p}")
        return p
    os.makedirs(RAW, exist_ok=True)
    part, t = p + ".part", time.time()
    for attempt in range(1, retries + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        hdr = {"User-Agent": "Mozilla/5.0"}
        if have:
            hdr["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(URL.format(y=y, m=m), headers=hdr)
            with urllib.request.urlopen(req, timeout=60) as r:
                total = int(r.headers.get("Content-Length", 0)) + (have if r.status == 206 else 0)
                with open(part, "ab" if r.status == 206 else "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
            if os.path.getsize(part) == total and _zip_ok(part):
                os.replace(part, p)
                log(f"downloaded {p} ({os.path.getsize(p) / 1e6:.1f} MB, {time.time() - t:.0f}s)")
                return p
            log(f"  {y}-{m}: incomplete/invalid after attempt {attempt}, retrying")
            if os.path.getsize(part) >= total:
                os.remove(part)
        except (urllib.error.URLError, OSError) as e:
            log(f"  {y}-{m}: attempt {attempt} failed: {e}")
    raise RuntimeError(f"download failed for {y}-{m:02d}")


def _save(df, path):
    try:
        df.to_parquet(path, index=False)
    except Exception:
        path = path.replace(".parquet", ".csv")
        df.to_csv(path, index=False)
    return path


def _r(x, nd=3):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v, nd) for v in x]
    return x


def compact(full: dict) -> dict:
    mm = {}
    for t, d in full["models"]["targets"].items():
        mm[t] = {"best_model": d["best_model"], "best_baseline_on_test": d["best_baseline_on_test"],
                 "relative_improvement_vs_best_baseline": d["relative_improvement_vs_best_baseline"],
                 "test": {}}
        for name, md in d["models"].items():
            te = dict(md["test"])
            te.pop("calibration_table", None)
            te.pop("signed_error_quantiles", None)
            mm[t]["test"][name] = te
        if d["kind"] == "classification":
            mm[t]["calibration_table_best_model_test"] = d["models"][d["best_model"]]["test"]["calibration_table"]
    return _r({"generated_utc": full["generated_utc"], "source": full["source"], "months_used": full["months_used"],
               "counts": full["counts"], "exclusions": full["exclusions"], "rules": full["rules"],
               "distributions": full["distributions"], "split": full["models"]["split"],
               "n_model_rows": full["models"]["n"], "features": full["models"]["features"],
               "model_metrics_test": mm, "notes": full["notes"]}, 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--months", type=int, default=6)
    ap.add_argument("--skip-download", action="store_true", help="use only zips already in data/bts/raw")
    a = ap.parse_args(argv)

    if a.skip_download:
        months = sorted((int(y), int(m)) for y, m in
                        (re.findall(r"_(\d{4})_(\d{1,2})\.zip$", p)[0] for p in glob.glob(os.path.join(RAW, "*.zip"))))
        months = months[-a.months:]
    else:
        months = latest_months(a.months)
    if not months:
        raise SystemExit("no BTS months available (download failed and nothing cached)")
    print("months:", months)
    bos_parts, other_parts, raw_rows, failed = [], [], {}, []
    for y, m in months:
        try:
            p = _zip_path(y, m) if a.skip_download else download(y, m)
        except RuntimeError as e:
            print("WARNING:", e)
            failed.append(f"{y}-{m:02d}")
            continue
        b, o = R.read_month_zip(p)
        raw_rows[f"{y}-{m:02d}"] = int(len(b))
        bos_parts.append(b)
        other_parts.append(o)
        print(f"{y}-{m:02d}: {len(b)} BOS legs, {len(o)} other legs of BOS tails")
    bos = pd.concat(bos_parts, ignore_index=True)
    other = pd.concat(other_parts, ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    _save(bos, os.path.join(OUT, "bos_legs.parquet"))
    _save(other, os.path.join(OUT, "bos_tail_other_legs.parquet"))

    legs = R.prepare_legs(bos)
    rot, counts, outcome = R.match_rotations(legs, other)
    _save(rot.drop(columns=["in_act_arr_utc"]).assign(in_act_arr_utc=rot.in_act_arr_utc.astype(str)),
          os.path.join(OUT, "rotations.parquet"))
    n_in = int((legs.direction == "in").sum())
    n_matched = int((outcome == "matched").sum())
    assert n_matched + sum(counts.values()) == n_in
    print(f"inbound {n_in}, matched {n_matched}, exclusions {counts}")

    # months of the requested window only (late-September arrivals etc. stay; stray months dropped)
    wanted = {f"{y}-{m:02d}" for y, m in months} - set(failed)
    rot_m = rot[rot.month.isin(wanted)]
    res = M.train_and_evaluate(rot_m)
    best = res.pop("_best")
    M.save_models(best, {"months": sorted(wanted), "split": res["split"], "features": res["features"]})

    full = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": SOURCE, "months_used": sorted(wanted), "months_failed_download": failed,
        "counts": {"bos_leg_records": int(len(bos)), "bos_leg_records_by_month": raw_rows,
                   "bos_legs_after_dedup": int(len(legs)), "inbound_bos_arrivals": n_in,
                   "outbound_bos_departures": int((legs.direction == "out").sum()),
                   "other_legs_of_bos_tails": int(len(other)),
                   "matched_rotations": n_matched, "excluded": int(sum(counts.values())),
                   "matched_rotations_by_month": rot.month.value_counts().sort_index().to_dict()},
        "exclusions": counts,
        "rules": {"min_gate_ground_min": R.MIN_GROUND, "long_stay_gate_ground_min": R.MAX_GROUND,
                  "pairing": "same tail, immediately next scheduled leg in the tail's national sequence, must depart BOS"},
        "distributions": R.distribution_summary(rot),
        "models": res,
        "notes": ["gate ground time = outbound DepTime - inbound ArrTime (gate out - gate in)",
                  "landing_to_takeoff = outbound WheelsOff - inbound WheelsOn (comparable to ADS-B measure)",
                  "rotations whose gate ground time exceeds the long-stay cutoff are excluded, so distributions describe turns <= 6 h",
                  "models use only information available when the inbound reaches the gate",
                  "BTS covers only reporting (large U.S.) carriers; foreign and many charter flights are absent"],
    }
    os.makedirs("reports", exist_ok=True)
    with open(os.path.join("reports", "empirical_results.json"), "w") as f:
        json.dump(_r(full, 4), f, indent=1, default=str)
    with open(os.path.join("docs", "empirical.json"), "w") as f:
        json.dump(compact(full), f, separators=(",", ":"), default=str)
    for t, d in res["targets"].items():
        print(t, "best:", d["best_model"])
        for n, md in d["models"].items():
            te = md["test"]
            print(f"   {n:32s}", {k: round(te[k], 3) for k in ("MAE", "RMSE", "median_AE", "brier", "F1", "roc_auc")
                                  if k in te and te[k] is not None})
    print("wrote reports/empirical_results.json, docs/empirical.json, data/bts/models.pkl")


if __name__ == "__main__":
    main()
