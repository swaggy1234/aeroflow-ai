# AeroFlow AI: Boston Logan turnaround model

A student project for SCHM 3310. It tracks real aircraft at Boston Logan, models how long an
aircraft turnaround takes at the gate, and compares two ways of scheduling ground crews.

## Open it (no install)

**https://swaggy1234.github.io/aeroflow-ai/**

Two tabs:

- **Live operations:** real aircraft around Boston Logan, refreshed every 30 seconds by the hosted
  backend. Landings and takeoffs are inferred from ADS-B. Each landing gets its own
  turnaround forecast (10,000 simulated runs), and passenger-airline landings enter a simulated
  terminal (not Logan's real one) whose gates, crews and equipment you can set, with
  conventional and AI-assisted crew scheduling run side by side on the same arrivals. The
  hosted copy uses [adsb.fi](https://adsb.fi) open data because OpenSky may block cloud servers.
  The laptop version uses OpenSky.
- **How the forecast works (Monte Carlo):** runs entirely in your browser. Pick a real arrival or an
  aircraft type and it shows, step by step, how that aircraft's forecast on the live page is built. Move any slider and it re-runs
  10,000 simulated turnarounds. It has five sections:
  1. the sequential baseline, checked against the formulas;
  2. parallel tasks and the critical path;
  3. a busy pier comparing first come, first served with Hungarian-algorithm scheduling, on
     identical random draws;
  4. the small regression, which is the only machine-learning part;
  5. real Logan ground times, from a saved snapshot of the multi-day recording.

Every value is labelled as observed, inferred, simulated or an assumption. Task durations are
placeholder assumptions, and all delays and savings are simulated estimates.

The backend runs on Render's free plan. If nobody has opened it for a while it may take about a
minute to wake up. The Monte Carlo tab works even while it is waking.

### Hosting it (maintainers)

- **Backend:** [Render](https://render.com) free web service, created from [render.yaml](render.yaml)
  (New > Blueprint, then pick this repo). No card is needed.
  - The model is trained during the build, so startup is quick.
  - `KEEPALIVE=1` makes the server request its own `/healthz` every 10 minutes, because otherwise
    the free plan sleeps after 15 idle minutes and polling stops. One service running all month
    fits in the free 750 hours.
  - The free plan never bills; it pauses when its allowance runs out.
- **Website:** GitHub Pages serves `docs/`. After changing a page, rebuild it with:

      python scripts/build_pages.py --api https://YOUR-SERVICE.onrender.com

## Run it yourself

To run your own copy on a laptop, which polls OpenSky and can record for multi-day history
reports:

    pip install -r requirements.txt          # numpy, scipy, scikit-learn, pandas
    python -m aeroflow.live.server           # then open http://127.0.0.1:8765
    python -m aeroflow.live.server --demo    # synthetic aircraft, no internet needed

Optional: copy `.env.example` to `.env` and add free OpenSky API credentials for 30-second
updates instead of every 4 minutes. Full instructions, including recording, replay and the
history report, are in [README_LIVE.md](README_LIVE.md).

Tests: `python -m unittest discover -s tests -v`. The engine tests also need Node.js.

## Data and limits

Aircraft positions come from the [OpenSky Network](https://opensky-network.org) (laptop) and
[adsb.fi](https://adsb.fi) open data (hosted copy), both used for personal, research and
non-commercial purposes. Raw recordings are not included in this repository. This
is an educational prototype: it never issues instructions to aircraft and never connects to
operational systems.
