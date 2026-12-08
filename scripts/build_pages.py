"""Build the GitHub Pages copy of the app into docs/.

    ~/anaconda3/bin/python scripts/build_pages.py --api https://USER-aeroflow-ai.hf.space

docs/index.html (live map) and docs/montecarlo.html are the same pages the Python server
serves, with one line added that tells them where the hosted backend is (--api). The
Monte Carlo page runs entirely in the browser. docs/observed.json is a snapshot of the real
Logan ground times (summary statistics and minutes only, from reports/); raw OpenSky
recordings are never copied.
"""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from aeroflow.live.observed import observed_digest  # noqa: E402

STATIC = os.path.join(ROOT, "aeroflow", "live", "static")
DOCS = os.path.join(ROOT, "docs")
API_FILE = os.path.join(ROOT, "scripts", "pages_api_url.txt")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", help="URL of the hosted backend (remembered in scripts/pages_api_url.txt)")
    ap.add_argument("--keep-snapshot", action="store_true", help="do not refresh docs/observed.json")
    ap.add_argument("--keep-snapshot-flights", action="store_true", help="do not refresh docs/recorded_flights.json")
    a = ap.parse_args(argv)
    api = a.api
    if api:
        with open(API_FILE, "w") as f:
            f.write(api.rstrip("/") + "\n")
    elif os.path.exists(API_FILE):
        api = open(API_FILE).read().strip()
    api = (api or "").rstrip("/")
    os.makedirs(DOCS, exist_ok=True)
    cfg = f'<script>window.AEROFLOW_API = {json.dumps(api)};</script>\n</head>'
    for src, dst in (("live.html", "index.html"), ("montecarlo.html", "montecarlo.html")):
        with open(os.path.join(STATIC, src), encoding="utf-8") as f:
            html = f.read()
        assert html.count("</head>") == 1, f"{src}: page layout changed, update build_pages.py"
        with open(os.path.join(DOCS, dst), "w", encoding="utf-8") as f:
            f.write(html.replace("</head>", cfg))
    shutil.copy(os.path.join(STATIC, "mc_engine.js"), os.path.join(DOCS, "mc_engine.js"))
    shutil.copy(os.path.join(ROOT, "aeroflow", "config", "task_params.json"), os.path.join(DOCS, "task_params.json"))
    snap = os.path.join(DOCS, "observed.json")
    d = observed_digest(os.path.join(ROOT, "reports"))
    if a.keep_snapshot or (not d["sources"] and os.path.exists(snap)):
        print("Kept the existing docs/observed.json")
    else:
        for s in d["sources"]:
            s.pop("file", None)                  # local paths mean nothing online
        d["snapshot_local"] = datetime.now(ZoneInfo("America/New_York")).strftime("%b %d, %Y %H:%M %Z")
        with open(snap, "w", encoding="utf-8") as f:
            json.dump(d, f, default=float)
    # real recorded turnarounds for the "real recorded day" replay: callsign, aircraft address and the
    # inferred landing / takeoff times only (no positions, no raw frames)
    hist = os.path.join(ROOT, "reports", "history_results.json")
    if os.path.exists(hist) and not a.keep_snapshot_flights:
        with open(hist, encoding="utf-8") as f:
            fl = json.load(f)["flights"]
        keep = ("icao24", "callsign", "airline", "landed_utc", "took_off_utc", "real_ground_min")
        out = {"about": "Real Logan turnarounds inferred from recorded ADS-B (landing and takeoff times). "
                        "Source: OpenSky Network, non-commercial research use.",
               "flights": [{k: x[k] for k in keep if k in x} for x in fl]}
        with open(os.path.join(DOCS, "recorded_flights.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, default=float)
    open(os.path.join(DOCS, ".nojekyll"), "w").close()
    print(f"Wrote docs/ (backend: {api or 'same origin'})")


if __name__ == "__main__":
    main()
