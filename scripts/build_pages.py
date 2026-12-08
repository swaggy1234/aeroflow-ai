"""Build the public website copy of the Monte Carlo page into docs/ (served by GitHub Pages).

    ~/anaconda3/bin/python scripts/build_pages.py

Copies aeroflow/live/static/montecarlo.html and mc_engine.js, and saves a snapshot of the
observed Logan ground times (summary statistics and ground-time minutes only, from reports/)
as docs/observed.json. Raw OpenSky recordings are never copied.
"""
import json
import os
import shutil
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from aeroflow.live.observed import observed_digest  # noqa: E402

REPO = "https://github.com/swaggy1234/aeroflow-ai"
STATIC = os.path.join(ROOT, "aeroflow", "live", "static")
DOCS = os.path.join(ROOT, "docs")


def main():
    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(STATIC, "montecarlo.html"), encoding="utf-8") as f:
        html = f.read()
    flag = f'<script>window.AEROFLOW_STATIC = true; window.AEROFLOW_REPO = {json.dumps(REPO)};</script>\n'
    marker = '<script src="mc_engine.js"></script>'
    assert marker in html, "page layout changed: update build_pages.py"
    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
        f.write(html.replace(marker, flag + marker))
    shutil.copy(os.path.join(STATIC, "mc_engine.js"), os.path.join(DOCS, "mc_engine.js"))
    d = observed_digest(os.path.join(ROOT, "reports"))
    for s in d["sources"]:
        s.pop("file", None)                      # local paths mean nothing online
    d["snapshot_local"] = datetime.now(ZoneInfo("America/New_York")).strftime("%b %d, %Y %H:%M %Z")
    with open(os.path.join(DOCS, "observed.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, default=float)
    open(os.path.join(DOCS, ".nojekyll"), "w").close()
    print(f"Wrote docs/ ({len(d['sources'])} observed source(s), "
          f"{sum(len(s.get('ground_min', [])) for s in d['sources'])} ground times)")


if __name__ == "__main__":
    main()
