"""Real Logan turnarounds from OpenSky's flight lists (no multi-day recording needed).

    # 1. download past days (needs OPENSKY_CLIENT_ID / OPENSKY_CLIENT_SECRET in .env)
    ~/anaconda3/bin/python -m aeroflow.live.flights_history fetch --from 2026-12-01 --to 2026-12-07
    # 2. analyse what was downloaded (offline; same simulation as the recordings report)
    ~/anaconda3/bin/python -m aeroflow.live.flights_history analyse data/flights

Endpoints (OpenSky REST docs): /flights/arrival and /flights/departure with airport=KBOS.
OpenSky builds these lists in a nightly batch, so only the previous day or earlier is available.
They use a separate credit bucket from the live map. Each request covers one UTC day (under
24 h, the cheapest band).

What each number is:
  INFERRED (by OpenSky)  which flights arrived at / departed from KBOS, callsign, icao24,
                         arrival = lastSeen, departure = firstSeen (last and first ADS-B contact
                         of the flight, not wheels-on or wheels-off: either can sit a few minutes
                         away from the real landing or takeoff, depending on ground coverage)
  INFERRED (by us)       real ground time = next departure firstSeen - arrival lastSeen,
                         same icao24, kept if 20-180 min
  ASSUMPTION / SIMULATED exactly as in history.py

Raw API responses are saved unchanged under data/flights/ (one file per endpoint per day) so a
run can be repeated offline. Days that failed to download are reported as gaps, never filled.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Tuple

from aeroflow.live import history as H
from aeroflow.live.config import LiveConfig
from aeroflow.live.opensky import UA, OpenSkyClient

API = "https://opensky-network.org/api/flights/{kind}"
KINDS = ("arrival", "departure")
AIRPORT = "KBOS"
DAY_S = 86400
DEFAULT_DIR = "data/flights"
SOURCE_NAME = "OpenSky flight lists (KBOS arrivals and departures)"


class RateLimited(Exception):
    def __init__(self, retry_after: str):
        super().__init__(f"HTTP 429 rate limit; retry after {retry_after} s")
        self.retry_after = retry_after


# --------------------------------------------------------------------------- download

def utc_day(d: date) -> Tuple[int, int]:
    """[00:00:00, 23:59:59] UTC of day d: under 24 h, so one request stays in the cheapest band."""
    b = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())
    return b, b + DAY_S - 1


def file_for(out_dir: str, kind: str, d: date, airport: str = AIRPORT) -> str:
    return os.path.join(out_dir, f"{airport.lower()}_{kind}_{d.isoformat()}.json")


def http_get(url: str, headers: dict, timeout: float = 60.0) -> Tuple[int, object]:
    """Return (status, parsed JSON or None). 404 is OpenSky's answer for "no flights in this window"."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 429:
            raise RateLimited(e.headers.get("X-Rate-Limit-Retry-After-Seconds") or "?")
        return e.code, None


def fetch_window(kind: str, begin: int, end: int, cfg: LiveConfig, airport: str = AIRPORT,
                 client: Optional[OpenSkyClient] = None, get: Callable = http_get) -> dict:
    """One request. Returns the record that is saved to disk (raw flights unchanged)."""
    rec = {"endpoint": f"flights/{kind}", "airport": airport, "begin": begin, "end": end,
           "fetched_utc": time.time(), "authenticated": cfg.authenticated, "status": None, "error": None,
           "flights": []}
    headers = {"User-Agent": UA}
    try:
        tok = (client or OpenSkyClient(cfg))._get_token()
        if tok:
            headers["Authorization"] = "Bearer " + tok
    except Exception as e:
        rec["error"] = f"token request failed: {type(e).__name__}: {e}"
        return rec
    q = urllib.parse.urlencode({"airport": airport, "begin": begin, "end": end})
    try:
        status, data = get(API.format(kind=kind) + "?" + q, headers)
    except RateLimited:
        raise
    except Exception as e:  # network down, DNS, timeout, bad JSON
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec
    rec["status"] = status
    if status == 200 and isinstance(data, list):
        rec["flights"] = data
    elif status == 404:
        rec["note"] = "OpenSky returned 404: no flights found for this window"
    elif status in (401, 403):
        rec["error"] = (f"HTTP {status}: check OPENSKY_CLIENT_ID / OPENSKY_CLIENT_SECRET" if cfg.authenticated else
                        f"HTTP {status}: OpenSky refused an anonymous request; flight lists need "
                        f"OPENSKY_CLIENT_ID / OPENSKY_CLIENT_SECRET in .env")
    else:
        rec["error"] = f"HTTP {status}" + (": unexpected response body" if status == 200 else "")
    return rec


def is_ok(rec: dict) -> bool:
    return rec.get("error") is None and rec.get("status") in (200, 404)


def fetch_range(start: date, end: date, cfg: LiveConfig, out_dir: str = DEFAULT_DIR, airport: str = AIRPORT,
                refresh: bool = False, pause_s: float = 1.0, today: Optional[date] = None,
                get: Callable = http_get, log: Callable = print) -> dict:
    """Download arrivals and departures for every UTC day start..end (inclusive). Files that were
    already downloaded successfully are kept unless refresh=True. Stops at the first 429."""
    today = today or datetime.now(timezone.utc).date()
    os.makedirs(out_dir, exist_ok=True)
    client = OpenSkyClient(cfg)
    res = {"saved": [], "kept": [], "failed": [], "skipped_not_available": [], "rate_limited": None}
    if not cfg.authenticated:
        log("No OpenSky credentials found: trying anonymously. If OpenSky refuses, add "
            "OPENSKY_CLIENT_ID / OPENSKY_CLIENT_SECRET to .env.")
    d = start
    while d <= end:
        if d >= today:
            res["skipped_not_available"].append(d.isoformat())
            log(f"  {d}: skipped, OpenSky publishes a day's flights in its nightly batch (previous day or earlier)")
            d += timedelta(days=1)
            continue
        for kind in KINDS:
            path = file_for(out_dir, kind, d, airport)
            if not refresh and os.path.exists(path):
                try:
                    with open(path, encoding="utf-8") as fh:
                        good = is_ok(json.load(fh))
                    if good:
                        res["kept"].append(path)
                        continue
                except (OSError, ValueError):
                    pass
            try:
                rec = fetch_window(kind, *utc_day(d), cfg, airport, client, get)
            except RateLimited as e:
                res["rate_limited"] = str(e)
                log(f"  {d} {kind}: {e}. Stopping; run the same command later to continue.")
                return res
            with open(path, "w", encoding="utf-8") as f:
                json.dump(rec, f)
            if is_ok(rec):
                res["saved"].append(path)
                log(f"  {d} {kind:9s}: {len(rec['flights'])} flights")
            else:
                res["failed"].append(path)
                log(f"  {d} {kind:9s}: FAILED ({rec['error']}); saved the error, the day stays a gap")
            if pause_s:
                time.sleep(pause_s)
        d += timedelta(days=1)
    return res


# --------------------------------------------------------------------------- load and convert

def expand(path: str) -> List[str]:
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.json")))
    if any(c in path for c in "*?["):
        return sorted(glob.glob(path))
    return [path] if os.path.exists(path) else []


def is_synthetic_record(rec: dict) -> bool:
    """Test fixtures say so explicitly; DEMO callsigns are the synthetic demo feed's marker."""
    return bool(rec.get("synthetic")) or any((f.get("callsign") or "").strip().startswith("DEMO")
                                             for f in rec.get("flights") or [])


def load_records(path: str) -> Tuple[List[dict], dict]:
    recs, bad = [], []
    for p in expand(path):
        try:
            with open(p, encoding="utf-8") as fh:
                r = json.load(fh)
            if not isinstance(r, dict) or "endpoint" not in r:
                raise ValueError("not a flights file")
            r["_file"] = p
            recs.append(r)
        except (OSError, ValueError) as e:
            bad.append({"file": p, "error": str(e)})
    return recs, {"files": [r["_file"] for r in recs], "bad_files": bad}


def events_from_records(recs: List[dict]) -> List[dict]:
    """Arrival -> landing event at lastSeen; departure -> departure event at firstSeen.
    Same shape as tracker events so history.pair_turnarounds can pair them. Duplicates from
    overlapping files are dropped."""
    seen, out = set(), []
    for r in recs:
        if not is_ok(r):
            continue
        kind = r["endpoint"].split("/")[-1]
        for f in r.get("flights") or []:
            icao = (f.get("icao24") or "").lower()
            t = f.get("lastSeen") if kind == "arrival" else f.get("firstSeen")
            if not icao or t is None:
                continue
            key = (kind, icao, f.get("firstSeen"), f.get("lastSeen"))
            if key in seen:
                continue
            seen.add(key)
            out.append({"kind": "landing" if kind == "arrival" else "departure", "icao24": icao,
                        "callsign": (f.get("callsign") or "").strip(), "t_utc": float(t),
                        "source": "opensky_flights"})
    out.sort(key=lambda e: e["t_utc"])
    return out


def coverage(recs: List[dict], gap_s: float = H.GAP_S) -> Tuple[Optional[Tuple[float, float]], List[dict], dict]:
    """Covered window, gaps (a time is covered only if BOTH arrivals and departures downloaded
    fine), and per-endpoint counts. Failed downloads and missing days become gaps."""
    ok = {k: sorted((r["begin"], r["end"]) for r in recs if is_ok(r) and r["endpoint"].endswith(k)) for k in KINDS}
    allw = [w for k in KINDS for w in ok[k]]
    stats = {k: {"windows_ok": len(ok[k]),
                 "windows_failed": sum(1 for r in recs if r["endpoint"].endswith(k) and not is_ok(r)),
                 "flights": sum(len(r.get("flights") or []) for r in recs if is_ok(r) and r["endpoint"].endswith(k))}
             for k in KINDS}
    if not allw:
        return None, [], stats
    lo, hi = min(w[0] for w in allw), max(w[1] for w in allw)
    holes = []
    for k in KINDS:
        cur = lo
        for b, e in ok[k]:
            if b > cur + 1:
                holes.append((cur, b))
            cur = max(cur, e)
        if cur < hi:
            holes.append((cur, hi))
    holes.sort()
    merged: List[List[float]] = []
    for b, e in holes:
        if merged and b <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([b, e])
    gaps = [{"start_utc": float(b), "end_utc": float(e), "minutes": round((e - b) / 60, 1)}
            for b, e in merged if e - b > gap_s]
    return (float(lo), float(hi)), gaps, stats


def source_info(n_files: int, window_h: float, stats: dict, bad_files: List[dict]) -> dict:
    a, d = stats["arrival"], stats["departure"]
    cov = (f"{n_files} OpenSky flight file(s) ({a['windows_ok']} arrival and {d['windows_ok']} departure day(s) "
           f"downloaded, {a['windows_failed'] + d['windows_failed']} failed"
           + (f", {len(bad_files)} unreadable" if bad_files else "")
           + f"): {a['flights']} arrivals and {d['flights']} departures at KBOS")
    return {
        "kind": "opensky_flights", "name": SOURCE_NAME, "unit": "files",
        "data_label": "OPENSKY FLIGHT LISTS (KBOS)",
        "coverage_text": cov,
        "coverage_phrase": f"{n_files} OpenSky flight file(s) covering {window_h} h",
        "empty_hint": "Download more consecutive days (fetch --from ... --to ...).",
        "times_phrase": "arrival and departure times from OpenSky's flight lists",
        "hourly_note": "Arrivals per hour from OpenSky's KBOS arrival list (time = last ADS-B contact). "
                       "Shaded bands are periods where the arrival or departure list is missing: no data, "
                       "nothing filled in.",
        "provenance": [
            ["Which flights arrived and departed, callsigns, icao24", "t-inf", "INFERRED (by OpenSky)",
             "OpenSky Network /flights/arrival and /flights/departure for KBOS, built from ADS-B in OpenSky's "
             "nightly batch; raw responses saved under data/flights"],
            ["Landing and takeoff times, real ground time", "t-inf", "INFERRED",
             "Landing = the arrival's last ADS-B contact, takeoff = the departure's first contact; either can be "
             "a few minutes from the real wheels-on / wheels-off depending on ground coverage"],
        ],
        "exclusion_note": '. "No departure seen" includes aircraft that left after the last downloaded day '
                          "and flights OpenSky did not list.",
        "gap_note": "Days whose arrival or departure list is missing or failed to download are shown as shaded "
                    "bands and listed below. Nothing was filled in.",
        "caveats": [
            "OpenSky's flight lists are an estimate: the airport is assigned from where the track starts or ends, "
            "so some flights can be missing or attributed to a nearby airport.",
            "Because lastSeen and firstSeen are contact times rather than gate times, the real ground time can "
            "be off by a few minutes in either direction.",
        ],
    }


def analyse(path: str = DEFAULT_DIR, out_html: str = "reports/flights_history_report.html",
            taxi_out: float = H.TAXI_OUT, taxi_in: float = H.TAXI_IN, estimator=None,
            cfg: Optional[LiveConfig] = None, verbose: bool = False) -> dict:
    cfg = cfg or LiveConfig.from_env()
    recs, finfo = load_records(path)
    if not recs:
        raise SystemExit(f"No OpenSky flight files found at {path}. Run the fetch command first.")
    window, gaps, stats = coverage(recs)
    if window is None:
        raise SystemExit("Every flight file in the folder is a failed download; nothing to analyse. "
                         "Check the error inside the files and fetch again.")
    events = events_from_records(recs)
    pairs, excl = H.pair_turnarounds(events)
    scen, sims, rows = H.simulate_pairs(pairs, cfg, taxi_in, taxi_out, estimator, verbose)
    synth = sum(1 for r in recs if is_synthetic_record(r))
    src = source_info(len(recs), round((window[1] - window[0]) / 3600, 2), stats, finfo["bad_files"])
    summary = H.summarise([], gaps, events, pairs, excl, rows, cfg.tz, taxi_in, taxi_out, finfo["files"],
                          len(finfo["bad_files"]), synth, len(recs) - synth, window=window, source=src)
    paths = H.write_outputs(summary, rows, out_html, stem="flights_history")
    return {"summary": summary, "flights": rows, "paths": paths, "scenarios": scen, "sims": sims,
            "events": events}


# --------------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description="Real Logan turnarounds from OpenSky's KBOS flight lists")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download arrivals and departures for past UTC days")
    f.add_argument("--from", dest="start", required=True, help="first UTC day, YYYY-MM-DD")
    f.add_argument("--to", dest="end", help="last UTC day, YYYY-MM-DD (default: yesterday)")
    f.add_argument("--dir", default=DEFAULT_DIR)
    f.add_argument("--refresh", action="store_true", help="download again even if a good file exists")
    a_ = sub.add_parser("analyse", help="analyse downloaded files (offline)")
    a_.add_argument("path", nargs="?", default=DEFAULT_DIR, help="folder, file or glob of flight files")
    a_.add_argument("--out", default="reports/flights_history_report.html")
    a_.add_argument("--taxi-out", type=float, default=H.TAXI_OUT)
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        cfg = LiveConfig.from_env()
        start = date.fromisoformat(a.start)
        end = date.fromisoformat(a.end) if a.end else datetime.now(timezone.utc).date() - timedelta(days=1)
        print(f"Downloading KBOS arrivals and departures, {start} to {end} (UTC days, 2 requests per day)...")
        r = fetch_range(start, end, cfg, a.dir, refresh=a.refresh)
        print(f"Saved {len(r['saved'])}, already had {len(r['kept'])}, failed {len(r['failed'])}"
              + (f", not yet available {len(r['skipped_not_available'])} day(s)" if r["skipped_not_available"] else "")
              + (f". {r['rate_limited']}" if r["rate_limited"] else "") + f". Files in {a.dir}/")
        if r["saved"] or r["kept"]:
            print(f"Next: ~/anaconda3/bin/python -m aeroflow.live.flights_history analyse {a.dir}")
    else:
        print("Loading OpenSky flight files and pairing arrivals with departures...", flush=True)
        res = analyse(a.path, a.out, taxi_out=a.taxi_out, verbose=True)
        H.print_summary(res["summary"], res["paths"])


if __name__ == "__main__":
    main()
