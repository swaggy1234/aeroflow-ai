"""Add display-rounded columns to the exported dashboard files (values shown exactly as stored)."""
import json, os, sys
D = sys.argv[1] if len(sys.argv) > 1 else "dash_data"
CODE = open(__file__).read()

def clk(m):
    if m is None: return None
    t = int(round(6 * 60 + m)) % 1440
    return f"{t // 60:02d}:{t % 60:02d}"

def r(v, n):
    return None if v is None else (int(round(v)) if n == 0 else round(v, n))

def load(n): return json.load(open(os.path.join(D, n + ".json")))
def save(n, obj):
    obj["meta"].append({"label": "dashboard_display.py", "value": CODE, "type": "code", "lang": "python"})
    json.dump(obj, open(os.path.join(D, n + ".json"), "w"), separators=(",", ":"))

SCL = {x["scenario"]: x["label"] for x in load("scenarios")["rows"]}
f = load("flights")
for x in f["rows"]:
    x["gate_no"] = None if x["gate"] is None else x["gate"] + 1
    for k in ["sched_in", "arrival", "in_block", "ready", "sched_out", "off_block"]:
        x[k + "_clock"] = clk(x[k])
    x["delay_min"] = r(x["dep_delay"], 0)
save("flights", f)
RT = ["boarding", "baggage", "cleaning", "catering", "fuel", "inspection", "tug"]
for name in ["replay_kpis", "policy_means"]:
    o = load(name)
    for x in o["rows"]:
        x["scenario_label"] = SCL[x["scenario"]]
        x["on_time_pct_1dp"] = r(x["on_time_pct"], 1)
        x["total_delay_min_0dp"] = r(x["total_delay_min"], 0)
        x["total_cost_0dp"] = r(x["total_cost"], 0)
        x["mean_turnaround_1dp"] = r(x["mean_turnaround"], 1)
        if "runtime_s" in x: x["runtime_ms"] = r(x["runtime_s"] * 1000, 0)
        for t in RT:
            if f"util_{t}" in x: x[f"util_{t}_pct"] = r(100 * x[f"util_{t}"], 1)
    save(name, o)
p = load("paired_results")
for x in p["rows"]:
    b = x["baseline_mean"]
    x["scenario_label"] = SCL[x["scenario"]]
    x["pct_diff_2dp"] = r(x["pct_diff"], 2)
    x["pct_lo_2dp"] = r(100 * x["ci95_lo"] / b, 2)
    x["pct_hi_2dp"] = r(100 * x["ci95_hi"] / b, 2)
    x["crosses_zero_text"] = "Yes" if x["crosses_zero"] else "No"
    x["share_better_pct"] = r(100 * x["share_seeds_better"], 0)
save("paired_results", p)
m = load("model_b")
for x in m["rows"]:
    for k in ["MAE_min", "RMSE_min", "MedAE_min", "bias_min", "path_cv", "pi80_coverage"]:
        x[k + "_2dp"] = r(x[k], 2)
save("model_b", m)
a = load("assignment_snapshots")
for x in a["rows"]:
    x["cost_display"] = r(x["cost"], 0); x["clock"] = clk(x["t"])
    x["eligible_clock"] = clk(x["task_eligible_t"]); x["avail_clock"] = clk(x["unit_avail_t"])
save("assignment_snapshots", a)
n = load("decision_notes")
for x in n["rows"]:
    x["clock"] = clk(x["t"]); x["slack_min"] = r(x["slack_est"], 0)
    x["cost_0dp"] = r(x["cost"], 0); x["next_best_0dp"] = r(x["next_best_cost"], 0)
save("decision_notes", n)
e = load("events")
e["rows"] = [x for x in e["rows"] if x["type"] not in ("ASSIGN", "ARRIVE", "IN_BLOCK", "READY", "OFF_BLOCK")]
save("events", e)
print("ok", {k: os.path.getsize(os.path.join(D, k)) for k in sorted(os.listdir(D))})
