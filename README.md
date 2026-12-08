# AeroFlow AI: Boston Logan turnaround model

A student project for SCHM 3310. It tracks real aircraft at Boston Logan, models how long an
aircraft turnaround (landing to the next departure) takes, and compares two ways of scheduling
ground crews.

## Try it in your browser (no install)

**https://swaggy1234.github.io/aeroflow-ai/**

This is the interactive Monte Carlo and scheduling page. It runs entirely in your browser. Move
any slider (task times, crews, vehicles, weather, late arrivals) and it re-runs 10,000 simulated
turnarounds. It has five sections:

1. **The professor's model:** nine tasks with triangular time distributions, added one after
   another. The mean, variance, standard deviation, 95% confidence interval and probability of
   delay are checked against the formulas.
2. **Parallel tasks:** the same draws, with tasks overlapping as they do on a real ramp, so the
   turnaround is the longest chain of dependent tasks.
3. **A busy pier:** limited crews and vehicles shared between several aircraft. Conventional
   (first come, first served) scheduling is compared with optimized scheduling (Hungarian
   algorithm), on identical random draws.
4. **The machine-learning part:** a small regression that predicts task times from passengers
   and bags.
5. **Real Logan data:** landing-to-takeoff times inferred from OpenSky ADS-B recordings, shown
   as a saved snapshot on the website.

Every value on the page is labelled as observed, inferred, simulated or an assumption. Task
durations are placeholder assumptions, and all delays and savings are simulated estimates.

## Run it yourself

The live map polls OpenSky for real aircraft, so it needs Python running on a computer; it
cannot run on the website. To run it:

    pip install -r requirements.txt          # numpy, scipy, scikit-learn, pandas
    python -m aeroflow.live.server           # then open http://127.0.0.1:8765
    python -m aeroflow.live.server --demo    # synthetic aircraft, no internet needed

Optional: copy `.env.example` to `.env` and add free OpenSky API credentials for 30-second
updates instead of every 4 minutes. Full instructions, including recording, replay and the
history report, are in [README_LIVE.md](README_LIVE.md).

To refresh the website copy after changing the page:

    python scripts/build_pages.py            # rebuilds docs/ (GitHub Pages serves this folder)

Tests: `python -m unittest discover -s tests -v`. The engine tests also need Node.js.

## Data and limits

Aircraft positions come from the [OpenSky Network](https://opensky-network.org), used for
research and non-commercial purposes. Raw recordings are not included in this repository. This
is an educational prototype: it never issues instructions to aircraft and never connects to
operational systems.
