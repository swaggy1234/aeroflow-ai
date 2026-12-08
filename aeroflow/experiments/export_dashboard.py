"""Export AeroFlow simulation outputs as dashboard data files ({rows, meta} JSON).

Everything exported is SIMULATED: a synthetic Boston-inspired schedule, placeholder
task durations, and a world calibrated to a PLACEHOLDER 78% baseline on-time rate.
Replay runs: evaluation seed 0 for every scenario x policy. Experiment: seeds 0-29,
paired by seed (common random numbers). Model B trained on seeds 1000-1199.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from aeroflow.experiments.calibrate import calibrate_offset
from aeroflow.experiments.run import build_estimators, paired, policies, run_grid
from aeroflow.metrics import kpis
from aeroflow.metrics.costs import CostParams
from aeroflow.sim.engine import simulate
from aeroflow.sim.scenario import SCENARIOS, named
from aeroflow.sim.taskgraph import TASKS

OUT = sys.argv[1] if len(sys.argv) > 1 else "dash_data"
SEEDS = range(0, 30)
CODE = open(__file__).read()

LABELS = {"routine": "Routine operations", "high_congestion": "High congestion (24 aircraft)",
          "crew_shortage": "Crew shortage (1 cleaning + 1 baggage team out 07:00-09:00)",
          "equipment_failure": "Equipment failure (1 fuel truck out 06:45-08:45)",
          "weather": "Weather: inbound holds 07:00-08:00, released in a cluster",
          "ground_stop": "Departure restriction 07:30-08:30 (simplified ground stop)"}
PLABELS = {"1_fcfs_standard": "1 · Conventional FCFS", "2_least_slack_rule": "2 · Least-slack rule",
           "3_opt_historical_mean": "3 · Optimizer + historical averages",
           "4_opt_ml_predictions": "4 · Optimizer + ML predictions (AI-assisted)"}


def clean(v):
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 3)
    if isinstance(v, np.integer):
        return int(v)
    return v


def dump(name, rows, extra_meta):
    rows = [{k: clean(v) for k, v in r.items()} for r in rows]
    meta = [{"label": "export_dashboard.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Provenance", "value": "simulated (synthetic scenario, placeholder parameters)"}] + extra_meta
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump({"rows": rows, "meta": meta}, f, separators=(",", ":"))
    return len(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    cost = CostParams()
    cal = calibrate_offset()
    off = cal["buffer_offset_min"]
    hist, ml, mrep = build_estimators(off)
    mk = policies(hist, ml, cost)

    # ---------- replay runs (seed 0)
    sc_rows, fl_rows, task_rows, ev_rows, kpi_rows, note_rows, snap_rows = [], [], [], [], [], [], []
    for sc_name in SCENARIOS:
        sc = named(sc_name, 0, buffer_offset=off)
        sc_rows.append({"scenario": sc_name, "label": LABELS[sc_name], "n_aircraft": len(sc.aircraft),
                        "n_gates": sc.n_gates, "wide_gates": ",".join(map(str, sc.wide_gates)),
                        "resources": json.dumps(sc.resources), "disruptions": json.dumps(sc.disruptions),
                        "seed": 0})
        for m in mk:
            p = m()
            sim = simulate(named(sc_name, 0, buffer_offset=off), p)
            k = kpis.compute(sim, cost)
            kpi_rows.append({"key": f"{sc_name}|{p.name}", "scenario": sc_name, "policy": p.name,
                             "policy_label": PLABELS[p.name], **k})
            for a in sim.ac.values():
                s = a.spec
                fl_rows.append({"key": f"{sc_name}|{p.name}|{s.flight_id}", "scenario": sc_name, "policy": p.name,
                                "flight": s.flight_id, "ac": s.idx, "category": s.category, "seats": s.seats,
                                "pax": s.pax, "bags": s.bags, "gate": a.gate, "sched_in": s.sched_in,
                                "arrival": s.arrival, "in_block": a.in_block, "ready": a.ready_t,
                                "sched_out": s.sched_out, "off_block": a.off_block,
                                "dep_delay": None if a.off_block is None else a.off_block - s.sched_out,
                                "provenance": "simulated"})
                for n, ts in a.tasks.items():
                    task_rows.append({"scenario": sc_name, "policy": p.name, "ac": s.idx, "flight": s.flight_id,
                                      "task": n, "resource": TASKS[n].resource, "eligible_t": ts.eligible_t,
                                      "assign_t": ts.assign_t, "start": ts.start, "end": ts.end,
                                      "unit": ts.unit, "gate": a.gate})
            for e in sim.event_log:
                if e["type"] in ("ASSIGN", "ARRIVE", "IN_BLOCK", "READY", "OFF_BLOCK", "UNIT_UNAVAILABLE",
                                 "UNIT_RESTORED", "RESTRICTION_START", "RESTRICTION_END",
                                 "DISRUPTION_START", "DISRUPTION_END"):
                    ev_rows.append({"scenario": sc_name, "policy": p.name, "t": e["t"], "type": e["type"],
                                    "ac": e.get("ac"), "task": e.get("task"), "unit": e.get("unit"),
                                    "gate": e.get("gate"), "travel": e.get("travel")})
            if p.name == "4_opt_ml_predictions":
                flights = {a.spec.idx: a.spec.flight_id for a in sim.ac.values()}
                for nt in p.notes:
                    note_rows.append({"scenario": sc_name, "flight": flights[nt["ac"]], **nt})
                # keep up to 3 informative matrices per scenario (most candidate rows)
                for j, sn in enumerate(sorted(p.snapshots, key=lambda x: -len(x["rows"]))[:3]):
                    for i, (ac, task, e, el) in enumerate(sn["rows"]):
                        for c, (uid, avail, fr) in enumerate(sn["slots"]):
                            snap_rows.append({"scenario": sc_name, "snapshot": j, "t": sn["t"], "rtype": sn["rtype"],
                                              "row": i, "flight": flights[ac], "task": task,
                                              "task_eligible_now": el, "task_eligible_t": e,
                                              "col": c, "unit": uid, "unit_free_now": fr, "unit_avail_t": avail,
                                              "cost": sn["cost"][i][c],
                                              "chosen": (i, c) in [tuple(x) for x in sn["chosen"]]})

    # ---------- experiment (30 seeds)
    df = run_grid(mk, SCENARIOS, SEEDS, cost, off)
    means = df.groupby(["scenario", "policy"]).agg(
        n_seeds=("seed", "count"), total_cost=("total_cost", "mean"), total_delay_min=("total_delay_min", "mean"),
        on_time_pct=("on_time_pct", "mean"), mean_turnaround=("mean_turnaround", "mean"),
        mean_gate_wait=("mean_gate_wait", "mean"), recovery_min=("recovery_min", "mean"),
        runtime_s=("runtime_s", "mean")).reset_index()
    means["key"] = means.scenario + "|" + means.policy
    means["policy_label"] = means.policy.map(PLABELS)
    pr = []
    for metric in ["total_cost", "total_delay_min", "on_time_pct"]:
        for p in ["2_least_slack_rule", "3_opt_historical_mean", "4_opt_ml_predictions"]:
            pr.append(paired(df, "1_fcfs_standard", p, metric))
        pr.append(paired(df, "3_opt_historical_mean", "4_opt_ml_predictions", metric))
    pr = pd.concat(pr)
    pr["key"] = pr.scenario + "|" + pr.metric + "|" + pr.baseline + "|" + pr.policy
    pr["policy_label"] = pr.policy.map(PLABELS)
    pr["crosses_zero"] = (pr.ci95_lo <= 0) & (pr.ci95_hi >= 0)

    mb_rows = []
    for name in ["historical_mean", "gradient_boosting"]:
        r = dict(mrep[name]); r["estimator"] = name; r["path_cv"] = mrep["path_cv"][name]
        r.setdefault("pi80_coverage", None)
        mb_rows.append(r)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    common = [{"label": "Exported", "value": now},
              {"label": "Calibration", "value": json.dumps(cal)}]
    counts = {
        "scenarios": dump("scenarios", sc_rows, common),
        "flights": dump("flights", fl_rows, common),
        "tasks": dump("tasks", task_rows, common),
        "events": dump("events", ev_rows, common),
        "replay_kpis": dump("replay_kpis", kpi_rows, common),
        "decision_notes": dump("decision_notes", note_rows, common),
        "assignment_snapshots": dump("assignment_snapshots", snap_rows, common),
        "policy_means": dump("policy_means", means.to_dict("records"), common + [{"label": "Seeds", "value": "0-29"}]),
        "paired_results": dump("paired_results", pr.to_dict("records"), common + [{"label": "Seeds", "value": "0-29 paired"}]),
        "model_b": dump("model_b", mb_rows, common + [{"label": "Caveat", "value": mrep["caveat"]}]),
    }
    print(json.dumps({"counts": counts, "seconds": round(time.time() - t0, 1), "calibration": cal}))


if __name__ == "__main__":
    main()
