"""Observed Logan ground times for the Monte Carlo page, read from the history reports already on disk.

Nothing is computed or invented here: it repeats what history.py / flights_history.py wrote
(reports/history_results.json, reports/flights_history_results.json). A missing report is
simply absent from the answer.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

SOURCES = (("history", "Recorded live ADS-B (this laptop)"),
           ("flights_history", "OpenSky flight lists (KBOS)"))


def observed_digest(report_dir: str = "reports") -> Dict[str, List[dict]]:
    out: List[dict] = []
    for stem, name in SOURCES:
        path = os.path.join(report_dir, f"{stem}_results.json")
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            s = d["summary"]
        except (OSError, ValueError, KeyError) as e:
            out.append({"stem": stem, "name": name, "file": path, "error": f"unreadable report: {e}"})
            continue
        a = s.get("assumptions", {})
        out.append({
            "stem": stem, "name": name, "file": path,
            "data_label": s.get("data_label"), "synthetic": bool(s.get("synthetic_frames")),
            "generated_local": s.get("generated_local"),
            "window_start_utc": s.get("window_start_utc"), "window_end_utc": s.get("window_end_utc"),
            "window_hours": s.get("window_hours"), "gap_hours": s.get("gap_hours"),
            "events": s.get("events"), "pairs": s.get("pairs"), "exclusions": s.get("exclusions"),
            "real_ground_min": s.get("real_ground_min"),
            "ground_min": [f["real_ground_min"] for f in d.get("flights", []) if f.get("real_ground_min") is not None],
            "taxi_in_min": a.get("taxi_in_min"), "taxi_out_min": a.get("taxi_out_min"),
            "min_turn_min": a.get("min_turn_min"), "max_turn_min": a.get("max_turn_min"),
        })
    return {"sources": out}
