"""History analysis: real Logan turnarounds from recordings, AI vs conventional scheduling.

    ~/anaconda3/bin/python -m aeroflow.live.history data/recordings --out reports/history_report.html

What each number is:
  LIVE_OBSERVED   positions in the recordings (OpenSky ADS-B)
  INFERRED        landing and takeoff times, real ground time (takeoff - landing), airline
  ASSUMPTION      taxi-in 6 min, taxi-out 15 min, 8 piers x 8 gates, crew numbers per pier
  SIMULATED       in-block, scheduled departure (derived from the real takeoff), passengers,
                  bags, task durations, crew activity, ready and off-block times

Real aircraft leave on their schedule, not when they are ready, so the simulation never says
"faster than the real crews". The real-world question it answers is: could each policy have
had the aircraft ready by the time it really left? AI vs conventional is a fair head-to-head
because both policies get identical simulated flights and durations.
Recording gaps are listed, never filled.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from aeroflow.live.config import LiveConfig
from aeroflow.live.feeds import load_frames
from aeroflow.live.livesim import WIDE_TYPES, _rng, load_types
from aeroflow.live.opensky import parse_states
from aeroflow.live.tracker import AIRLINES, REGIONAL, SMALL_PROP, Tracker
from aeroflow.metrics.costs import CostParams
from aeroflow.sim.engine import simulate
from aeroflow.sim.policies import FCFSPolicy, RollingOptPolicy
from aeroflow.sim.scenario import DEFAULT_RESOURCES, AircraftSpec, Scenario, true_duration
from aeroflow.sim.taskgraph import TASKS

GAP_S = 300.0                  # a recording gap longer than this is reported
MIN_TURN, MAX_TURN = 20.0, 180.0
TAXI_IN = 6.0                  # assumption, minutes
TAXI_OUT = 15.0                # assumption, minutes (configurable with --taxi-out)
N_PIERS, GATES_PER_PIER = 8, 8
SAME_MIN = 0.5                 # |FCFS ready - AI ready| below this counts as "same"
POLICIES = ("fcfs", "ai")
POLICY_LABEL = {"fcfs": "Conventional (first come, first served)", "ai": "AI-assisted (look-ahead + ML durations)"}
EXCLUSION_REASONS = ("no_departure_seen", "next_event_is_landing", "ground_too_short", "long_stay", "small_prop")


# --------------------------------------------------------------------------- data

def find_gaps(frames: List[dict], gap_s: float = GAP_S) -> List[dict]:
    out = []
    for a, b in zip(frames, frames[1:]):
        d = b["fetched_utc"] - a["fetched_utc"]
        if d > gap_s:
            out.append({"start_utc": a["fetched_utc"], "end_utc": b["fetched_utc"], "minutes": round(d / 60, 1)})
    return out


def is_synthetic(states: List[dict]) -> bool:
    """DemoFeed marks its aircraft: origin_country "Synthetic", callsigns DEMO###."""
    return any(s.get("origin_country") == "Synthetic" or (s.get("callsign") or "").startswith("DEMO") for s in states)


def detect_events(frames: List[dict], cfg: Optional[LiveConfig] = None, stats: Optional[dict] = None) -> List[dict]:
    """Run the live tracker over every frame in order; return inferred landings and departures."""
    tr = Tracker(cfg or LiveConfig())
    out, synthetic, real = [], 0, 0
    for fr in frames:
        states = parse_states(fr["payload"])
        if states:                                   # an empty frame is neither
            if is_synthetic(states):
                synthetic += 1
            else:
                real += 1
        out += tr.update(states, fr["fetched_utc"])
    if stats is not None:
        stats["synthetic_frames"], stats["real_frames"] = synthetic, real
    return out


def prefix(callsign: str) -> str:
    return (callsign or "")[:3].upper()


def pair_turnarounds(events: List[dict], min_turn: float = MIN_TURN,
                     max_turn: float = MAX_TURN) -> Tuple[List[dict], Counter]:
    """Pair each landing with the same aircraft's next event. Returns (pairs, exclusions)."""
    by_ac: Dict[str, List[dict]] = defaultdict(list)
    for e in sorted(events, key=lambda e: e["t_utc"]):
        by_ac[e["icao24"]].append(e)
    pairs, excl = [], Counter({k: 0 for k in EXCLUSION_REASONS})
    for icao, evs in by_ac.items():
        for i, e in enumerate(evs):
            if e["kind"] != "landing":
                continue
            nxt = evs[i + 1] if i + 1 < len(evs) else None
            if prefix(e["callsign"]) in SMALL_PROP:
                excl["small_prop"] += 1
            elif nxt is None:
                excl["no_departure_seen"] += 1
            elif nxt["kind"] == "landing":
                excl["next_event_is_landing"] += 1
            else:
                ground = (nxt["t_utc"] - e["t_utc"]) / 60.0
                if ground < min_turn:
                    excl["ground_too_short"] += 1
                elif ground > max_turn:
                    excl["long_stay"] += 1
                else:
                    pairs.append({"icao24": icao, "callsign": e["callsign"] or icao,
                                  "callsign_out": nxt["callsign"] or "",
                                  "airline": AIRLINES.get(prefix(e["callsign"]), ""),
                                  "landed_utc": e["t_utc"], "took_off_utc": nxt["t_utc"],
                                  "real_ground_min": round(ground, 1)})
    pairs.sort(key=lambda p: p["landed_utc"])
    return pairs, excl


def pier_of(icao24: str) -> int:
    return int(hashlib.sha256(icao24.lower().encode()).hexdigest()[:8], 16) % N_PIERS


# --------------------------------------------------------------------------- simulation

def origin_for(first_epoch: float, tz: str) -> float:
    """06:00 local on or before the first landing."""
    local = datetime.fromtimestamp(first_epoch, ZoneInfo(tz))
    o = local.replace(hour=6, minute=0, second=0, microsecond=0)
    if local < o:
        o -= timedelta(days=1)
    return o.timestamp()


def build_spec(idx: int, p: dict, origin: float, types: Dict[str, str], taxi_in: float,
               taxi_out: float) -> Tuple[AircraftSpec, dict]:
    """Simulated flight for one real turnaround. Draws follow LiveSim._spec (RNG keyed by
    icao24 and landing minute) so the same aircraft gets the same draws in both places."""
    r = _rng(p["icao24"], int(p["landed_utc"] // 60))
    tc = types.get(p["icao24"].lower(), "")
    cat = "wide" if tc in WIDE_TYPES else "narrow"
    if cat == "wide":
        seats, basis = int(r.integers(250, 301)), "aircraft database: wide-body"
    elif prefix(p["callsign"]) in REGIONAL:
        seats, basis = int(r.integers(50, 77)), "regional operator (callsign prefix)"
    else:
        seats, basis = int(r.integers(140, 191)), ("aircraft database" if tc else "assumed narrow-body: type unknown")
    pax = int(round(seats * float(np.clip(r.beta(17, 3.2), 0.4, 1.0))))
    bags = int(round(pax * float(r.uniform(0.6, 1.1))))
    t_in = (p["landed_utc"] - origin) / 60.0 + taxi_in
    std = (p["took_off_utc"] - origin) / 60.0 - taxi_out
    flags = []
    if std < t_in:
        std = t_in
        flags.append("real_turn_shorter_than_taxi_assumptions")
    hour = (6 * 60 + t_in) / 60.0 % 24
    durs = {t: true_duration(t, cat, pax, bags, hour,
                             float(_rng(p["icao24"], t, int(p["landed_utc"])).lognormal(-0.03, 0.25)))
            for t in TASKS}
    spec = AircraftSpec(idx, p["callsign"], cat, seats, pax, bags, t_in, std, 0.0, durs)
    return spec, {"category": cat, "type_code": tc or None, "seats": seats, "pax": pax, "bags": bags,
                  "category_basis": basis, "flags": flags}


def train_estimator():
    """Same Model B training as LiveSim (synthetic data, a few seconds)."""
    from aeroflow.ml import model_b as mb
    X, y, _ = mb.dataset(range(1000, 1080))
    est = mb.MLEstimator().fit(X, y)
    est.cv = mb.path_cv(est, range(1200, 1215))
    return est


def make_policies(estimator) -> Dict[str, object]:
    return {"fcfs": FCFSPolicy(),
            "ai": RollingOptPolicy(estimator, CostParams(), horizon=5.0, alpha=1.0, name="4_opt_ml_predictions")}


def build_scenarios(pairs: List[dict], tz: str, types: Dict[str, str], taxi_in: float = TAXI_IN,
                    taxi_out: float = TAXI_OUT) -> Tuple[float, Dict[int, Scenario], Dict[Tuple[int, int], dict]]:
    """One scenario per pier. Returns (origin, scenarios, info keyed by (pier, idx))."""
    if not pairs:
        return 0.0, {}, {}
    origin = origin_for(pairs[0]["landed_utc"], tz)
    horizon = (max(p["took_off_utc"] for p in pairs) - origin) / 60.0 + 2 * 24 * 60
    specs: Dict[int, List[AircraftSpec]] = defaultdict(list)
    info = {}
    for p in pairs:
        pier = pier_of(p["icao24"])
        idx = len(specs[pier])
        spec, extra = build_spec(idx, p, origin, types, taxi_in, taxi_out)
        specs[pier].append(spec)
        info[(pier, idx)] = {**p, **extra, "pier": pier}
    scen = {pier: Scenario(f"bos_pier_{pier + 1}", 0, sp, GATES_PER_PIER, [0, 1], dict(DEFAULT_RESOURCES), [],
                           horizon=horizon)
            for pier, sp in sorted(specs.items())}
    return origin, scen, info


def run_policies(scenarios: Dict[int, Scenario], estimator, verbose: bool = False) -> Dict[str, Dict[int, object]]:
    out: Dict[str, Dict[int, object]] = {k: {} for k in POLICIES}
    for pier, sc in scenarios.items():
        if verbose:
            print(f"  simulating pier {pier + 1}/{N_PIERS}: {len(sc.aircraft)} flights, both policies...", flush=True)
        for key, pol in make_policies(estimator).items():   # fresh policy objects per pier
            out[key][pier] = simulate(sc, pol)
    return out


# --------------------------------------------------------------------------- results

def _q(xs, q):
    return None if not xs else round(float(np.percentile(xs, q)), 1)


def bootstrap_ci(d: np.ndarray, stat, n: int = 2000, seed: int = 0) -> Tuple[Optional[float], Optional[float]]:
    if len(d) < 2:
        return None, None
    r = np.random.default_rng(seed)
    vals = [stat(d[r.integers(0, len(d), len(d))]) for _ in range(n)]
    return round(float(np.percentile(vals, 2.5)), 2), round(float(np.percentile(vals, 97.5)), 2)


def flight_rows(origin: float, info: dict, sims: Dict[str, Dict[int, object]], tz: str) -> List[dict]:
    zone = ZoneInfo(tz)
    loc = lambda e: None if e is None else datetime.fromtimestamp(e, zone).strftime("%Y-%m-%d %H:%M")
    ep = lambda m: None if m is None else origin + m * 60.0
    rows = []
    for (pier, idx), f in sorted(info.items(), key=lambda kv: kv[1]["landed_utc"]):
        row = {"callsign": f["callsign"], "callsign_out": f["callsign_out"], "airline": f["airline"],
               "icao24": f["icao24"], "pier": pier + 1, "category": f["category"], "seats": f["seats"],
               "category_basis": f["category_basis"],
               "landed_local": loc(f["landed_utc"]), "took_off_local": loc(f["took_off_utc"]),
               "landed_utc": f["landed_utc"], "took_off_utc": f["took_off_utc"],
               "real_ground_min": f["real_ground_min"], "flags": ";".join(f["flags"])}
        spec = sims["fcfs"][pier].ac[idx].spec
        row["sim_std_local"] = loc(ep(spec.sched_out))
        row["sim_std_utc"] = ep(spec.sched_out)
        for k in POLICIES:
            a = sims[k][pier].ac[idx]
            ready = a.ready_t
            row[f"{k}_in_block_local"] = loc(ep(a.in_block))
            row[f"{k}_ready_local"] = loc(ep(ready))
            row[f"{k}_off_block_local"] = loc(ep(a.off_block))
            row[f"{k}_ready_min"] = None if ready is None else round(ready, 2)
            row[f"{k}_ready_margin_min"] = None if ready is None else round(spec.sched_out - ready, 1)
            row[f"{k}_late_vs_real_min"] = (None if a.off_block is None
                                            else round(max(0.0, a.off_block - spec.sched_out), 1))
        rows.append(row)
    return rows


def summarise(frames, gaps, events, pairs, excl, rows, tz, taxi_in, taxi_out, files, bad_lines,
              synthetic_frames: int = 0, real_frames: Optional[int] = None,
              window: Optional[Tuple[float, float]] = None, source: Optional[dict] = None) -> dict:
    """`frames` are recorded frames. For another source (OpenSky flight lists) pass frames=[], the
    covered `window` and a `source` dict (unit, data_label, text used by the report)."""
    zone = ZoneInfo(tz)
    t0, t1 = window if window else (frames[0]["fetched_utc"], frames[-1]["fetched_utc"])
    steps = [b["fetched_utc"] - a["fetched_utc"] for a, b in zip(frames, frames[1:])]
    landings = [e for e in events if e["kind"] == "landing"]
    s = {"generated_local": datetime.now(zone).strftime("%Y-%m-%d %H:%M %Z"), "airport": "BOS", "tz": tz,
         "files": files, "bad_lines": bad_lines, "frames": len(frames) if not source else len(files),
         "unit": (source or {}).get("unit", "frames"), "synthetic_frames": synthetic_frames,
         "data_label": ("SYNTHETIC" if synthetic_frames and not real_frames else
                        f"MIXED: contains synthetic {(source or {}).get('unit', 'frames')}" if synthetic_frames
                        else (source or {}).get("data_label", "RECORDED (OpenSky)")),
         "window_start_utc": t0, "window_end_utc": t1, "window_hours": round((t1 - t0) / 3600, 2),
         "median_poll_s": round(float(np.median(steps)), 1) if steps else None,
         "gaps": gaps, "gap_hours": round(sum(g["minutes"] for g in gaps) / 60, 2),
         "events": {"landings": len(landings), "departures": sum(e["kind"] == "departure" for e in events)},
         "pairs": len(pairs), "exclusions": dict(excl),
         "assumptions": {"taxi_in_min": taxi_in, "taxi_out_min": taxi_out, "piers": N_PIERS,
                         "gates_per_pier": GATES_PER_PIER, "crews_per_pier": dict(DEFAULT_RESOURCES),
                         "min_turn_min": MIN_TURN, "max_turn_min": MAX_TURN}}
    g = [r["real_ground_min"] for r in rows]
    s["real_ground_min"] = {"median": _q(g, 50), "p10": _q(g, 10), "p90": _q(g, 90)}
    s["flags"] = dict(Counter(fl for r in rows for fl in r["flags"].split(";") if fl))
    pol = {}
    for k in POLICIES:
        margins = [r[f"{k}_ready_margin_min"] for r in rows if r[f"{k}_ready_margin_min"] is not None]
        late = [r[f"{k}_late_vs_real_min"] for r in rows if r[f"{k}_late_vs_real_min"] is not None]
        pol[k] = {"label": POLICY_LABEL[k],
                  "share_ready_by_real_departure": (round(sum(m >= 0 for m in margins) / len(rows), 3) if rows else None),
                  "not_ready_in_horizon": len(rows) - len(margins),
                  "total_min_late_vs_real": round(sum(late), 1),
                  "mean_min_late_vs_real": round(float(np.mean(late)), 2) if late else None,
                  "median_ready_margin_min": _q(margins, 50)}
    s["policies"] = pol
    d = np.array([r["fcfs_ready_min"] - r["ai_ready_min"] for r in rows
                  if r["fcfs_ready_min"] is not None and r["ai_ready_min"] is not None])
    h2h = {"n": int(len(d)), "definition": "FCFS ready time minus AI ready time, minutes (positive = AI earlier)",
           "median": round(float(np.median(d)), 2) if len(d) else None,
           "mean": round(float(np.mean(d)), 2) if len(d) else None,
           "median_ci95": bootstrap_ci(d, np.median), "mean_ci95": bootstrap_ci(d, np.mean),
           "ai_earlier": int((d >= SAME_MIN).sum()), "same": int((abs(d) < SAME_MIN).sum()),
           "ai_later": int((d <= -SAME_MIN).sum()),
           "ci_note": "Bootstrap over flights. Flights in the same pier share crews and are not independent, "
                      "so the interval is approximate."}
    s["head_to_head"] = h2h
    by_air = defaultdict(list)
    for r in rows:
        by_air[r["airline"] or f"unknown ({prefix(r['callsign']) or '?'})"].append(r)
    s["airlines"] = sorted([{
        "airline": a, "flights": len(rs), "median_real_ground_min": _q([r["real_ground_min"] for r in rs], 50),
        **{f"{k}_share_ready": round(sum(r[f"{k}_ready_margin_min"] is not None and r[f"{k}_ready_margin_min"] >= 0
                                         for r in rs) / len(rs), 3) for k in POLICIES},
        **{f"{k}_mean_late_min": round(float(np.mean([r[f"{k}_late_vs_real_min"] or 0 for r in rs])), 1) for k in POLICIES},
        "mean_ai_earlier_min": round(float(np.mean([r["fcfs_ready_min"] - r["ai_ready_min"] for r in rs
                                                     if r["fcfs_ready_min"] is not None and r["ai_ready_min"] is not None] or [0])), 2),
    } for a, rs in by_air.items()], key=lambda x: -x["flights"])
    # hourly real arrivals (all inferred landings, not only paired ones)
    h0 = int(t0 // 3600) * 3600
    nb = int((t1 - h0) // 3600) + 1
    cnt = Counter(int((e["t_utc"] - h0) // 3600) for e in landings)
    s["hourly_arrivals"] = [{"hour_start_utc": h0 + 3600 * i,
                             "label": datetime.fromtimestamp(h0 + 3600 * i, zone).strftime("%a %H:00"),
                             "landings": cnt.get(i, 0)} for i in range(nb)]
    # cumulative minutes behind the real departure, ordered by simulated STD
    cum = {k: 0.0 for k in POLICIES}
    series = []
    for r in sorted(rows, key=lambda r: r["sim_std_utc"]):
        for k in POLICIES:
            cum[k] += r[f"{k}_late_vs_real_min"] or 0.0
        series.append({"t_utc": r["sim_std_utc"], **{k: round(cum[k], 1) for k in POLICIES}})
    s["cumulative_late"] = series
    if source:
        s["source"] = source
    s["headline"] = headline(s)
    return s


def headline(s: dict) -> str:
    text = _headline(s)
    if s.get("synthetic_frames"):
        unit = s.get("unit", "frames")
        origin = "synthetic test files" if unit != "frames" else "the synthetic demo feed"
        text = (f"{s['data_label']} TEST DATA, not real Logan traffic ({s['synthetic_frames']} of {s['frames']} "
                f"{unit} from {origin}). " + text.replace("real turnarounds at Logan", "turnarounds")
                .replace("No real turnarounds", "No turnarounds")
                .replace("real departure", "departure"))
    return text


def _headline(s: dict) -> str:
    n = s["pairs"]
    if n == 0:
        what = (s["source"]["coverage_phrase"] if s.get("source")
                else f"{s['frames']} recorded frames over {s['window_hours']} h")
        hint = s["source"]["empty_hint"] if s.get("source") else "Record longer, with OpenSky credentials."
        return (f"No real turnarounds could be analysed yet: {what} gave {s['events']['landings']} inferred landings and "
                f"{s['events']['departures']} departures, but no landing was followed by a departure of the "
                f"same aircraft {int(MIN_TURN)}-{int(MAX_TURN)} min later. " + hint)
    h, p = s["head_to_head"], s["policies"]
    ci = h["median_ci95"]
    pa, pf = p["ai"]["share_ready_by_real_departure"], p["fcfs"]["share_ready_by_real_departure"]
    if ci[0] is not None and ci[0] > 0:
        diff = f"the AI-assisted schedule had aircraft ready a median of {h['median']:.1f} min earlier than conventional scheduling (95% CI {ci[0]:.1f} to {ci[1]:.1f})"
    elif ci[1] is not None and ci[1] < 0:
        diff = f"conventional scheduling had aircraft ready a median of {-h['median']:.1f} min earlier than the AI-assisted schedule (95% CI {-ci[1]:.1f} to {-ci[0]:.1f})"
    else:
        diff = (f"there was no clear difference in ready time between AI-assisted and conventional scheduling "
                f"(median {h['median']:+.1f} min" + (f", 95% CI {ci[0]:+.1f} to {ci[1]:+.1f})" if ci[0] is not None else ")"))
    how = s["source"]["times_phrase"] if s.get("source") else "landing and takeoff inferred from ADS-B"
    return (f"On {n} real turnarounds at Logan ({how}, ground operations simulated), "
            f"{diff}. Simulated aircraft were ready by the real departure {pa:.0%} of the time with AI assistance "
            f"and {pf:.0%} with conventional scheduling.")


# --------------------------------------------------------------------------- output

def write_outputs(summary: dict, rows: List[dict], out_html: str, stem: str = "history") -> Dict[str, str]:
    d = os.path.dirname(out_html) or "."
    os.makedirs(d, exist_ok=True)
    paths = {"json": os.path.join(d, f"{stem}_results.json"), "csv": os.path.join(d, f"{stem}_flights.csv"),
             "html": out_html}
    with open(paths["json"], "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "flights": rows}, f, indent=1, default=float)
    cols = list(rows[0].keys()) if rows else ["callsign"]
    with open(paths["csv"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(render_html(summary, rows))
    return paths


def render_html(summary: dict, rows: List[dict]) -> str:
    data = json.dumps({"summary": summary, "flights": rows}, default=float).replace("</", "<\\/")
    return HTML.replace("/*__DATA__*/null", data)


def analyse(path: str, out_html: str = "reports/history_report.html", taxi_out: float = TAXI_OUT,
            taxi_in: float = TAXI_IN, estimator=None, cfg: Optional[LiveConfig] = None,
            verbose: bool = False) -> dict:
    cfg = cfg or LiveConfig.from_env()
    frames, finfo = load_frames(path)
    gaps = find_gaps(frames)
    stats: dict = {}
    events = detect_events(frames, cfg, stats)
    pairs, excl = pair_turnarounds(events)
    scen, sims, rows = simulate_pairs(pairs, cfg, taxi_in, taxi_out, estimator, verbose)
    summary = summarise(frames, gaps, events, pairs, excl, rows, cfg.tz, taxi_in, taxi_out,
                        finfo["files"], finfo["bad_lines"], stats.get("synthetic_frames", 0), stats.get("real_frames"))
    paths = write_outputs(summary, rows, out_html)
    return {"summary": summary, "flights": rows, "paths": paths, "scenarios": scen, "sims": sims}


def simulate_pairs(pairs: List[dict], cfg: LiveConfig, taxi_in: float, taxi_out: float, estimator=None,
                   verbose: bool = False):
    """Simulated ground ops for real turnarounds under both policies. Returns (scenarios, sims, rows)."""
    origin, scen, info = build_scenarios(pairs, cfg.tz, load_types(cfg.aircraft_db_csv), taxi_in, taxi_out)
    if scen and estimator is None:
        if verbose:
            print("Training the task-duration model on synthetic data (about 30 s)...", flush=True)
        estimator = train_estimator()
    sims = run_policies(scen, estimator, verbose) if scen else {k: {} for k in POLICIES}
    rows = flight_rows(origin, info, sims, cfg.tz) if scen else []
    return scen, sims, rows


def print_summary(s: dict, paths: dict) -> None:
    zone = ZoneInfo(s["tz"])
    t = lambda e: datetime.fromtimestamp(e, zone).strftime("%a %Y-%m-%d %H:%M")
    if s.get("synthetic_frames"):
        print(f"\n*** {s['data_label']}: {s['synthetic_frames']} of {s['frames']} {s.get('unit', 'frames')} "
              f"are synthetic test data ***")
    if s.get("source"):
        print("\n" + s["source"]["coverage_text"])
    else:
        print(f"\nRecordings: {len(s['files'])} file(s), {s['frames']} frames, {t(s['window_start_utc'])} -> "
              f"{t(s['window_end_utc'])} ({s['window_hours']} h), median poll {s['median_poll_s']} s"
              + (f", {s['bad_lines']} unreadable line(s) skipped" if s["bad_lines"] else ""))
    print(f"Gaps > 5 min: {len(s['gaps'])} totalling {s['gap_hours']} h")
    for g in s["gaps"][:15]:
        print(f"   {t(g['start_utc'])} -> {t(g['end_utc'])}  ({g['minutes']} min)")
    print(f"Inferred events: {s['events']['landings']} landings, {s['events']['departures']} departures")
    print(f"{'Turnarounds' if s.get('synthetic_frames') else 'Real turnarounds'} analysed: {s['pairs']}")
    print("Excluded landings: " + ", ".join(f"{k} {v}" for k, v in s["exclusions"].items()))
    if s["pairs"]:
        g = s["real_ground_min"]
        print(f"Real ground time (INFERRED): median {g['median']} min, p10-p90 {g['p10']}-{g['p90']} min")
        for k, p in s["policies"].items():
            print(f"  {p['label']}: ready by real departure {p['share_ready_by_real_departure']:.0%}, "
                  f"{p['total_min_late_vs_real']} min late in total (mean {p['mean_min_late_vs_real']}), "
                  f"median ready margin {p['median_ready_margin_min']} min")
        h = s["head_to_head"]
        print(f"  Head-to-head (FCFS ready - AI ready): median {h['median']} min, CI {h['median_ci95']}; "
              f"mean {h['mean']} min, CI {h['mean_ci95']}; AI earlier {h['ai_earlier']}, same {h['same']}, "
              f"later {h['ai_later']}")
    print("\n" + s["headline"])
    print("\nWrote " + ", ".join(paths.values()))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Analyse recorded Logan traffic: real turnarounds, AI vs conventional")
    ap.add_argument("recordings", help="a .jsonl file, a folder or a glob")
    ap.add_argument("--out", default="reports/history_report.html")
    ap.add_argument("--taxi-out", type=float, default=TAXI_OUT, help="assumed taxi-out minutes (default 15)")
    a = ap.parse_args(argv)
    print("Loading recordings and inferring landings and takeoffs...", flush=True)
    res = analyse(a.recordings, a.out, taxi_out=a.taxi_out, verbose=True)
    print_summary(res["summary"], res["paths"])


# --------------------------------------------------------------------------- report page
HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AeroFlow AI · Logan history report</title>
<style>
:root{--bg:#0a1424;--panel:#0f1c31;--panel2:#13233d;--line:#1f3352;--fg:#dbe6f5;--mut:#8ca2c2;--acc:#4cc3ff;--ok:#3ecf8e;--warn:#f2b84b;--bad:#ff6b6b;--sim:#ff8a5b;--ai:#4cc3ff;--fcfs:#f2b84b}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{padding:16px 22px;border-bottom:1px solid var(--line)}
h1{font-size:19px;margin:0 0 4px;font-weight:600}
h2{font-size:14px;margin:0 0 4px;font-weight:600}
.sub{color:var(--mut);font-size:12px}
main{padding:16px 22px;display:flex;flex-direction:column;gap:14px;max-width:1300px}
.headline{font-size:15.5px;line-height:1.5;background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--acc);border-radius:6px;padding:12px 14px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:10px 12px;min-width:0}
.big{font:600 24px/1.2 ui-monospace,SFMono-Regular,Menlo,monospace;margin:4px 0}
.note{color:var(--mut);font-size:11.5px;margin:0 0 8px}
.tag{font:600 10px ui-monospace,Menlo,monospace;letter-spacing:.04em;padding:1px 5px;border-radius:3px;border:1px solid;white-space:nowrap}
.t-live{color:var(--ok);border-color:#1f6b4b}.t-inf{color:var(--warn);border-color:#5a4620}.t-sim{color:var(--sim);border-color:#6b3a24}.t-asm{color:var(--mut);border-color:var(--line)}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
th{color:var(--mut);font-weight:500;text-align:left;border-bottom:1px solid var(--line);padding:4px 6px;white-space:nowrap}
th.sort{cursor:pointer}th.sort:hover{color:var(--fg)}
td{border-bottom:1px solid #16273f;padding:4px 6px;white-space:nowrap}
.num{text-align:right}
.scroll{max-height:460px;overflow:auto}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;color:var(--mut);font-size:11.5px;margin-top:4px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.pos{color:var(--ok)}.neg{color:var(--bad)}
ul{margin:4px 0 0 18px;padding:0}li{margin:3px 0}
svg text{font-family:system-ui,-apple-system,sans-serif}
.empty{color:var(--mut);padding:18px;text-align:center}
</style>
</head>
<body>
<header>
  <div id="synth" style="display:none;margin:0 0 8px;padding:8px 10px;border:1px solid #6b3a24;background:#2a1710;color:var(--sim);border-radius:4px;font-weight:600"></div>
  <h1>AeroFlow AI · Real Logan turnarounds: AI-assisted vs conventional ground scheduling</h1>
  <div class="sub" id="sub"></div>
</header>
<main>
  <div class="headline" id="headline"></div>
  <div class="cards" id="cards"></div>
  <section class="card"><h2>Real arrivals per hour <span class="tag t-inf">INFERRED</span></h2>
    <p class="note" id="hourly-note">Landings inferred from ADS-B (all detected landings, not only analysed turnarounds). Shaded bands are recording gaps longer than 5 minutes: no data, nothing filled in.</p>
    <div id="hourly"></div></section>
  <section class="card"><h2>Cumulative minutes behind the real departure <span class="tag t-sim">SIMULATED</span></h2>
    <p class="note">For each analysed flight, how many minutes the simulated pushback came after the scheduled departure derived from its real takeoff, added up over time.</p>
    <div id="cum"></div>
    <div class="legend"><span><span class="sw" style="background:var(--fcfs)"></span>Conventional (FCFS)</span><span><span class="sw" style="background:var(--ai)"></span>AI-assisted</span></div></section>
  <section class="card"><h2>By airline</h2>
    <p class="note">Airline inferred from the callsign prefix. Ground time is real (inferred); readiness and lateness are simulated.</p>
    <div class="scroll" id="airlines"></div></section>
  <section class="card"><h2>Every analysed flight</h2>
    <p class="note">Click a column heading to sort. Ready margin = simulated scheduled departure minus simulated ready time (positive = ready before the real departure). AI earlier = FCFS ready minus AI ready.</p>
    <div class="scroll" id="flights"></div></section>
  <section class="card"><h2>What's real, inferred and simulated</h2>
    <table id="prov"></table>
    <h2 style="margin-top:12px">Caveats</h2>
    <ul id="caveats"></ul></section>
  <section class="card"><h2>Recording coverage</h2><div id="coverage"></div></section>
</main>
<script id="data" type="application/json">/*__DATA__*/null</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const S = D.summary, F = D.flights;
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmtT = e => { if(e==null) return '—'; const d = new Date(e*1000); return d.toLocaleString('en-US',{timeZone:S.tz,weekday:'short',month:'short',day:'numeric',hour:'2-digit',minute:'2-digit',hour12:false}); };
const pct = v => v==null ? '—' : Math.round(v*100)+'%';
const num = (v,d=1) => v==null ? '—' : (+v).toFixed(d);
const sgn = (v,d=1) => v==null ? '—' : (v>0?'+':'')+(+v).toFixed(d);
const C = {fg:'#dbe6f5',mut:'#8ca2c2',line:'#1f3352',acc:'#4cc3ff',ai:'#4cc3ff',fcfs:'#f2b84b',gap:'rgba(255,107,107,.13)'};

const SRC = S.source || null;
document.getElementById('sub').textContent = SRC
  ? `Boston Logan · ${SRC.name} · ${fmtT(S.window_start_utc)} → ${fmtT(S.window_end_utc)} (${S.window_hours} h, ${S.frames} file(s)) · generated ${S.generated_local}`
  : `Boston Logan · ${fmtT(S.window_start_utc)} → ${fmtT(S.window_end_utc)} (${S.window_hours} h recorded, ${S.frames} frames, median poll ${S.median_poll_s ?? '—'} s) · generated ${S.generated_local}`;
if(SRC) document.getElementById('hourly-note').textContent = SRC.hourly_note;
document.getElementById('headline').textContent = S.headline;
if(S.synthetic_frames){ const b = document.getElementById('synth'); b.style.display = 'block'; b.textContent = `${S.data_label} TEST DATA: ${S.synthetic_frames} of ${S.frames} ${S.unit||'frames'} come from ${SRC?'synthetic test files':'the synthetic demo feed'}. This is not real Logan traffic.`; }

// ---- cards
(function(){
  const h = S.head_to_head, p = S.policies, g = S.real_ground_min, ci = h.median_ci95 || [null,null];
  const cards = [
    ['Real flights analysed', S.pairs, `${S.events.landings} landings inferred, ${Object.values(S.exclusions).reduce((a,b)=>a+b,0)} excluded`, 't-inf','INFERRED'],
    ['Real median ground time', g.median==null?'—':num(g.median,0)+' min', g.p10==null?'':`p10–p90: ${num(g.p10,0)}–${num(g.p90,0)} min`, 't-inf','INFERRED'],
    ['Conventional: ready by real departure', pct(p.fcfs.share_ready_by_real_departure), `mean ${num(p.fcfs.mean_min_late_vs_real)} min late vs real`, 't-sim','SIMULATED'],
    ['AI-assisted: ready by real departure', pct(p.ai.share_ready_by_real_departure), `mean ${num(p.ai.mean_min_late_vs_real)} min late vs real`, 't-sim','SIMULATED'],
    ['AI vs conventional, median ready difference', h.median==null?'—':sgn(h.median)+' min', ci[0]==null?'too few flights for an interval':`95% CI ${sgn(ci[0])} to ${sgn(ci[1])} min · AI earlier ${h.ai_earlier}, same ${h.same}, later ${h.ai_later}`, 't-sim','SIMULATED'],
  ];
  document.getElementById('cards').innerHTML = cards.map(([t,v,s,c,l]) =>
    `<div class="card"><div class="sub">${esc(t)} <span class="tag ${c}">${l}</span></div><div class="big">${esc(v)}</div><div class="sub">${esc(s)}</div></div>`).join('');
})();

// ---- hourly bar chart with gaps
(function(){
  const H = S.hourly_arrivals, box = document.getElementById('hourly');
  if(!H.length){ box.innerHTML = '<div class="empty">No data.</div>'; return; }
  const W = 1200, Ht = 220, L = 36, R = 8, T = 10, B = 34, n = H.length, bw = (W-L-R)/n;
  const max = Math.max(1, ...H.map(h=>h.landings)), y = v => T + (Ht-T-B)*(1 - v/max);
  const t0 = H[0].hour_start_utc, x = t => L + (t - t0)/3600*bw;
  let s = '';
  for(const g of S.gaps) s += `<rect x="${x(g.start_utc).toFixed(1)}" y="${T}" width="${Math.max(1,x(g.end_utc)-x(g.start_utc)).toFixed(1)}" height="${Ht-T-B}" fill="${C.gap}"><title>${SRC?'Data':'Recording'} gap: ${esc(fmtT(g.start_utc))} → ${esc(fmtT(g.end_utc))} (${g.minutes} min)</title></rect>`;
  for(let k=0;k<=4;k++){ const v = Math.round(max*k/4); s += `<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="${C.line}"/><text x="${L-5}" y="${y(v)+3}" text-anchor="end" fill="${C.mut}" font-size="10">${v}</text>`; }
  H.forEach((h,i) => { s += `<rect x="${(L+i*bw+1).toFixed(1)}" y="${y(h.landings).toFixed(1)}" width="${Math.max(1,bw-2).toFixed(1)}" height="${(Ht-B-y(h.landings)).toFixed(1)}" fill="${C.acc}"><title>${esc(h.label)}: ${h.landings} landings</title></rect>`; });
  const every = Math.max(1, Math.ceil(n/16));
  H.forEach((h,i) => { if(i%every===0) s += `<text x="${(L+i*bw+bw/2).toFixed(1)}" y="${Ht-B+14}" text-anchor="middle" fill="${C.mut}" font-size="10">${esc(h.label)}</text>`; });
  const total = H.reduce((a,h)=>a+h.landings,0);
  box.innerHTML = `<svg viewBox="0 0 ${W} ${Ht}" width="100%" role="img" aria-label="Bar chart of real landings per hour at Logan, ${total} landings over ${n} hours, with ${S.gaps.length} ${SRC?'data':'recording'} gaps shaded">${s}</svg>`;
})();

// ---- cumulative lateness lines
(function(){
  const P = S.cumulative_late, box = document.getElementById('cum');
  if(!P.length){ box.innerHTML = '<div class="empty">No analysed flights yet.</div>'; return; }
  const W = 1200, Ht = 240, L = 52, R = 10, T = 10, B = 30;
  const tmin = P[0].t_utc, tmax = Math.max(P[P.length-1].t_utc, tmin+60);
  const max = Math.max(1, ...P.map(p=>Math.max(p.fcfs,p.ai)));
  const x = t => L + (W-L-R)*(t-tmin)/(tmax-tmin), y = v => T + (Ht-T-B)*(1-v/max);
  let s = '';
  for(let k=0;k<=4;k++){ const v = max*k/4; s += `<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="${C.line}"/><text x="${L-5}" y="${y(v)+3}" text-anchor="end" fill="${C.mut}" font-size="10">${Math.round(v)}</text>`; }
  for(const g of S.gaps){ if(g.end_utc<tmin||g.start_utc>tmax) continue; const a = x(Math.max(g.start_utc,tmin)), b = x(Math.min(g.end_utc,tmax)); s += `<rect x="${a.toFixed(1)}" y="${T}" width="${Math.max(1,b-a).toFixed(1)}" height="${Ht-T-B}" fill="${C.gap}"/>`; }
  for(const [k,col] of [['fcfs',C.fcfs],['ai',C.ai]]){
    let d = `M${x(tmin).toFixed(1)},${y(0).toFixed(1)}`, prev = 0;
    for(const p of P){ d += ` L${x(p.t_utc).toFixed(1)},${y(prev).toFixed(1)} L${x(p.t_utc).toFixed(1)},${y(p[k]).toFixed(1)}`; prev = p[k]; }
    s += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2"/>`;
  }
  for(let k=0;k<=5;k++){ const t = tmin + (tmax-tmin)*k/5; s += `<text x="${x(t)}" y="${Ht-B+16}" text-anchor="middle" fill="${C.mut}" font-size="10">${esc(fmtT(t))}</text>`; }
  s += `<text x="12" y="${T+(Ht-T-B)/2}" fill="${C.mut}" font-size="10" transform="rotate(-90 12 ${T+(Ht-T-B)/2})" text-anchor="middle">minutes</text>`;
  const last = P[P.length-1];
  box.innerHTML = `<svg viewBox="0 0 ${W} ${Ht}" width="100%" role="img" aria-label="Line chart of cumulative simulated minutes behind real departures: conventional reaches ${Math.round(last.fcfs)} minutes, AI-assisted reaches ${Math.round(last.ai)} minutes">${s}</svg>`;
})();

// ---- airline table
(function(){
  const A = S.airlines, box = document.getElementById('airlines');
  if(!A.length){ box.innerHTML = '<div class="empty">No analysed flights yet.</div>'; return; }
  box.innerHTML = `<table><thead><tr><th>Airline</th><th class="num">Flights</th><th class="num">Real median ground (min)</th><th class="num">Conventional ready by real dep.</th><th class="num">AI ready by real dep.</th><th class="num">Conventional mean late (min)</th><th class="num">AI mean late (min)</th><th class="num">Mean AI earlier (min)</th></tr></thead><tbody>` +
    A.map(a => `<tr><td>${esc(a.airline)}</td><td class="num">${a.flights}</td><td class="num">${num(a.median_real_ground_min,0)}</td><td class="num">${pct(a.fcfs_share_ready)}</td><td class="num">${pct(a.ai_share_ready)}</td><td class="num">${num(a.fcfs_mean_late_min)}</td><td class="num">${num(a.ai_mean_late_min)}</td><td class="num ${a.mean_ai_earlier_min>0?'pos':a.mean_ai_earlier_min<0?'neg':''}">${sgn(a.mean_ai_earlier_min,2)}</td></tr>`).join('') + '</tbody></table>';
})();

// ---- flight table (sortable)
(function(){
  const box = document.getElementById('flights');
  if(!F.length){ box.innerHTML = '<div class="empty">No analysed flights yet.</div>'; return; }
  const cols = [
    ['callsign','Callsign',r=>esc(r.callsign)], ['airline','Airline',r=>esc(r.airline)], ['icao24','ICAO24',r=>esc(r.icao24)],
    ['pier','Pier',r=>r.pier,1], ['landed_utc','Landed (real)',r=>esc(r.landed_local)], ['took_off_utc','Took off (real)',r=>esc(r.took_off_local)],
    ['real_ground_min','Real ground (min)',r=>num(r.real_ground_min,0),1],
    ['fcfs_ready_margin_min','Conv. ready margin',r=>sgn(r.fcfs_ready_margin_min),1], ['ai_ready_margin_min','AI ready margin',r=>sgn(r.ai_ready_margin_min),1],
    ['fcfs_late_vs_real_min','Conv. late vs real',r=>num(r.fcfs_late_vs_real_min),1], ['ai_late_vs_real_min','AI late vs real',r=>num(r.ai_late_vs_real_min),1],
    ['d','AI earlier (min)',r=>sgn(r.d),1], ['flags','Flags',r=>esc(r.flags.replace(/_/g,' '))]];
  F.forEach(r => r.d = (r.fcfs_ready_min!=null && r.ai_ready_min!=null) ? +(r.fcfs_ready_min - r.ai_ready_min).toFixed(2) : null);
  let key = 'landed_utc', dir = 1;
  function draw(){
    const rows = [...F].sort((a,b) => { const u = a[key], v = b[key]; if(u==null) return 1; if(v==null) return -1; return (u>v?1:u<v?-1:0)*dir; });
    box.innerHTML = `<table><thead><tr>${cols.map(c=>`<th class="sort ${c[3]?'num':''}" data-k="${c[0]}" aria-sort="${key===c[0]?(dir>0?'ascending':'descending'):'none'}">${c[1]}${key===c[0]?(dir>0?' ▲':' ▼'):''}</th>`).join('')}</tr></thead><tbody>` +
      rows.map(r => `<tr>${cols.map(c=>`<td class="${c[3]?'num':''}">${c[2](r)}</td>`).join('')}</tr>`).join('') + '</tbody></table>';
    box.querySelectorAll('th.sort').forEach(th => th.onclick = () => { const k = th.dataset.k; dir = (k===key) ? -dir : 1; key = k; draw(); });
  }
  draw();
})();

// ---- provenance and caveats
(function(){
  const A = S.assumptions;
  const prov = (SRC ? SRC.provenance : [
    ['Aircraft positions, callsigns', 't-live','LIVE (recorded)', 'OpenSky Network ADS-B, recorded by this laptop'],
    ['Landing and takeoff times, real ground time', 't-inf','INFERRED', `Air/ground transitions near Logan; accurate to about one polling interval (${S.median_poll_s ?? '?'} s)`],
  ]).concat([
    ['Airline', 't-inf','INFERRED', 'From the callsign prefix'],
    ['Taxi-in, taxi-out, piers, gates, crews', 't-asm','ASSUMPTION', `Taxi-in ${A.taxi_in_min} min, taxi-out ${A.taxi_out_min} min, ${A.piers} piers × ${A.gates_per_pier} gates, crews per pier: ${Object.entries(A.crews_per_pier).map(([k,v])=>k+' '+v).join(', ')}`],
    ['Scheduled departure', 't-sim','SIMULATED', 'Real takeoff minus assumed taxi-out (no airline schedule is connected)'],
    ['Seats, passengers, bags, task durations', 't-sim','SIMULATED', 'Drawn per aircraft; same draws for both policies'],
    ['Crew assignments, ready, pushback times', 't-sim','SIMULATED', 'Event simulation under each policy'],
  ]);
  document.getElementById('prov').innerHTML = '<thead><tr><th>Item</th><th>Type</th><th>Source</th></tr></thead><tbody>' +
    prov.map(p => `<tr><td>${esc(p[0])}</td><td><span class="tag ${p[1]}">${p[2]}</span></td><td style="white-space:normal">${esc(p[3])}</td></tr>`).join('') + '</tbody>';
  const pf = S.policies.fcfs.share_ready_by_real_departure, pa = S.policies.ai.share_ready_by_real_departure;
  const cav = [
    'Real aircraft leave on their schedule, not when they are ready. A shorter simulated turnaround does not mean the real crews were slow; this report never compares simulated crews with real ones.',
    'The real-world check is only: could each policy have had the aircraft ready by the time it really left? The AI vs conventional comparison is fair because both see identical simulated flights and task durations.',
    'The scheduled departure is the real takeoff minus an assumed taxi-out, so it already includes any real departure delay. Flights whose real turn was shorter than the taxi assumptions are flagged.',
    'Task durations are placeholder priors, not measured at Logan. If both policies miss most real departures, our simulated durations are slower than reality: that is a calibration finding, not an AI result.',
    'The confidence interval is a bootstrap over flights. Flights at the same pier share crews and are not independent, so treat the interval as approximate.',
    'Excluded landings: ' + Object.entries(S.exclusions).map(([k,v])=>`${k.replace(/_/g,' ')} ${v}`).join(', ') + (SRC ? SRC.exclusion_note : '. "No departure seen" includes aircraft that left after the recording ended and takeoffs missed by slow polling.'),
    'Aircraft type is not in OpenSky data; narrow-body is assumed unless an aircraft database is supplied, and regional operators get 50–76 seats.',
    SRC ? SRC.gap_note : 'Recording gaps are shown as shaded bands and listed below. Nothing was filled in.',
  ].concat(SRC ? SRC.caveats : []);
  if(pf!=null && pa!=null && pf<0.5 && pa<0.5) cav.unshift('Both policies missed most real departures in this run. Read that as the simulated task durations being slower than Logan\'s real operation (a calibration finding), not as evidence about the AI.');
  document.getElementById('caveats').innerHTML = cav.map(c=>`<li>${esc(c)}</li>`).join('');
  const G = S.gaps;
  document.getElementById('coverage').innerHTML = `<p class="note">${SRC ? esc(SRC.coverage_text) : `${S.files.length} recording file(s), ${S.frames} frames${S.bad_lines?`, ${S.bad_lines} unreadable line(s) skipped`:''}`}. ${G.length} gap(s) longer than 5 min, ${S.gap_hours} h in total.</p>` +
    (G.length ? `<div class="scroll" style="max-height:220px"><table><thead><tr><th>Gap from</th><th>to</th><th class="num">Minutes</th></tr></thead><tbody>${G.map(g=>`<tr><td>${esc(fmtT(g.start_utc))}</td><td>${esc(fmtT(g.end_utc))}</td><td class="num">${g.minutes}</td></tr>`).join('')}</tbody></table></div>` : '');
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
