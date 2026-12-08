# AeroFlow AI — Live Logan mode

Real aircraft around Boston Logan on a live map, with each sampled landing handed to the
simulated ground-operations pier. Positions are real (OpenSky ADS-B); everything after
touchdown is simulated. The page always shows which mode is running.

## 1. Install (once)

You need Python 3.10+.

    cd aeroflow
    python -m venv .venv
    # macOS / Linux:  source .venv/bin/activate
    # Windows:        .venv\Scripts\activate
    pip install -r requirements.txt

## 2. Try it offline first (no account needed)

    python -m aeroflow.live.server --demo --speed 10

Open http://127.0.0.1:8765 . The badge says SYNTHETIC DEMO and every aircraft is called
DEMO###. `--speed 10` runs the clock 10x faster so landings and turnarounds appear quickly.

## 3. Go live

1. Create a free account at https://opensky-network.org and sign in.
2. Open your Account page, create an API client, and download `credentials.json`.
3. Put `credentials.json` in the `aeroflow` folder (it is git-ignored), or copy
   `.env.example` to `.env` and paste the client ID and secret there.
4. Run:

       python -m aeroflow.live.server

The badge says LIVE · OPENSKY. With credentials it refreshes every 30 s (about 2,900 of your
4,000 daily credits if left on 24 hours). Without credentials it still works anonymously but
refreshes only every 4 minutes (400 credits/day).

Stop with Ctrl+C.

## 4. Demo-day safety net (do this at rehearsal)

Live mode records every good update to `data/recordings/bos_YYYYMMDD_HHMMSS.jsonl`.
Run live mode for 30–60 minutes during a busy period (late afternoon is usually busy at Logan),
then in class, if Wi-Fi or OpenSky fails:

    python -m aeroflow.live.server --replay data/recordings/bos_....jsonl

The badge then says CACHED REPLAY · NOT LIVE and shows when it was recorded. Add `--speed 4`
to compress an hour into 15 minutes.

## 5. Recording for several days

    ./scripts/record_forever.sh

This runs the live server, restarts it 10 s after any crash, and keeps the Mac awake
(`caffeinate -i`) for as long as the script runs. Each restart writes a new
`data/recordings/bos_*.jsonl`; logs go to `data/logs/`. The page stays available at
http://127.0.0.1:8765 while it records.

- Keep the laptop **plugged in with the lid open**. Closing the lid still sleeps most Macs, and
  sleep, Wi-Fi drops or OpenSky outages leave gaps. Gaps are reported, never filled in.
- Use **OpenSky credentials** (step 3). They give 30 s polling, about 2,900 of the 4,000 daily
  credits. Anonymous 4-minute polling misses many landings and most real ground times.
- Expect about **25 MB of recordings per day**.
- Stop it with **Ctrl+C** in that terminal, or `pkill -f record_forever.sh` from another one.
  Do not run a second server on the same port at the same time; the script refuses to start
  if the port is taken.

## 6. Class day

Replay the recorded days fast (every recorded frame is replayed, so landings match real time):

    ~/anaconda3/bin/python -m aeroflow.live.server --replay data/recordings --speed 120

`--replay` accepts a file, a folder or a glob such as `"data/recordings/bos_202612*.jsonl"`.
The live page simulates the last 1–8 hours of landings (a terminal setting), so a multi-day
replay never builds an endless queue.

Build the history report (real flights, AI vs conventional scheduling), then open
`reports/history_report.html` in a browser. It is a single file and works offline:

    ~/anaconda3/bin/python -m aeroflow.live.history data/recordings --out reports/history_report.html

## 7. Past days without recording (OpenSky flight lists)

OpenSky publishes, in a nightly batch, every flight it saw arrive at or leave KBOS. Pairing
an aircraft's arrival with its next departure gives real turnarounds for past days, with no
laptop recording and no sleep gaps. This needs the OpenSky credentials in `.env`. The flight
lists use a separate credit budget from the live map, and only the previous day or earlier
is available.

    # download (2 requests per UTC day; raw responses saved in data/flights/)
    ~/anaconda3/bin/python -m aeroflow.live.flights_history fetch --from 2026-12-01 --to 2026-12-07
    # analyse offline -> reports/flights_history_report.html (the recordings report is not touched)
    ~/anaconda3/bin/python -m aeroflow.live.flights_history analyse data/flights

Rerunning `fetch` keeps files that were already downloaded and retries only the failed ones.
On a rate limit (HTTP 429) it stops; run the same command later to continue. A day that fails
to download stays a gap in the report and is never filled in.
Times are OpenSky's last ADS-B contact of the arrival and first contact of the departure, so
they are INFERRED and can be a few minutes from the real wheels-on and wheels-off times.

## 8. "How the forecast works" page (Monte Carlo)

With the server running, open <http://127.0.0.1:8765/montecarlo> (or click "Monte Carlo and
scheduling" on the live map). Everything runs in the browser. Change any control and it re-runs:

1. **Baseline:** nine tasks, each Triangular(min, most likely, max), added one after
   another. At least 10,000 Monte Carlo runs give the mean, variance, standard deviation, 95% CI and
   P(late). These are compared with the formulas E = Σ(a+b+c)/3, Var = Σ(a²+b²+c²−ab−ac−bc)/18
   and the normal curve.
2. **Parallel tasks with dependencies:** the same draws, with the turnaround taken as the longest
   chain (the critical path). The section also shows how often each task is critical, and applies
   the analytic formula along the main chain.
3. **A busy pier:** a bank of aircraft shares limited crews and vehicles. It compares conventional
   (first come, first served) scheduling, optimized (Hungarian algorithm) scheduling, and optimized
   scheduling with ML estimates, all on identical random draws, with paired 95% CIs.
4. **The ML part:** a linear regression of task duration on passengers and bags, trained on
   simulated aircraft.
5. **Observed Logan data:** real ground times from `reports/history_results.json` (and the OpenSky
   flight-list report if present). A button sets the scheduled turnaround from them.

To refresh section 5, rebuild the report with `~/anaconda3/bin/python -m aeroflow.live.history data/recordings`.
Task values are placeholder assumptions, and every delay or saving shown is a simulated estimate.

## What is real, inferred and simulated

| Item | Type |
| --- | --- |
| Position, altitude, speed, heading, climb rate, callsign | Live (OpenSky) |
| "Approaching", "on the ground at Logan", rough ETA, landing and departure times | Inferred from ADS-B |
| Airline name | Inferred from the callsign prefix |
| Aircraft type | Unavailable from OpenSky; narrow-body assumed unless you supply AIRCRAFT_DB_CSV |
| Gate, taxi-in, scheduled departure, passengers, bags, task durations, crews | Simulated |

Notes:
- An ADS-B "on ground" flag means the aircraft is on the airfield, not that it is at a gate.
- Live page controls: Arrivals (live Logan arrivals, or a reproducible synthetic demonstration),
  Scenario (Normal, High congestion, Resource disruption) and Simulation speed (1x, 10x, 60x).
  The simulation clock is shown separately from the observation clock of the live data. For a
  class demo open the page with `#demo`: the demonstration plays its 3-hour period at 60x.
- Arrivals can also be "A real recorded day": the real arrivals from the ADS-B recordings for one
  day (`#realday` opens it at 300x). Each aircraft's scheduled departure is the time it really
  pushed back (observed takeoff minus an assumed 15 min taxi-out), and the page shows the real
  landing-to-takeoff times next to the simulated ones. The real crews' work is not observable, so
  this compares two simulated methods on real arrivals; it never claims to beat the real crews.
- Scenarios are sized from the capacity formula in `aeroflow/live/livesim.py` (typical demand
  30 arrivals/h): Normal = 115% of demand, High congestion = 70% (the demonstration instead keeps
  the normal terminal and raises arrivals to 45/h), Resource disruption = normal terminal with half
  the baggage crews and fuel trucks and 1 in 8 tugs out for 2 h. They are fixed in advance and not
  tuned to favour either method; under Normal the AI-assisted method often makes no difference.
- Arrival modes: every eligible arrival, a capacity-adjusted sample (1 in ceil(arrival rate /
  sustainable rate)), or only ticked aircraft.
- Measures are kept separate: gate waiting, active turnaround (gate arrival to ready), readiness
  margin (scheduled departure minus ready), schedule buffer, departure delay, crew waiting and
  utilisation. Scheduled departures are fixed at arrival + buffer, so gate waiting counts as delay.
  Earlier readiness is reported but never counted as money saved.
- The simulated terminal is NOT Logan's real terminal. Its gates, crews, equipment, assumed
  schedule and which landings enter (every passenger-airline landing, only ones you tick, or a
  1-in-N sample) are settings on the live page ("Terminal settings"; open it directly with
  `#settings`). Defaults: 40 gates, 4x the original crews, every passenger-airline landing from
  the last 4 hours. Each browser's settings are its own run; changing them re-simulates the
  same real landings, so before/after is a like-for-like comparison.
- Aircraft that find every gate busy wait in a queue (shown with their wait). Both policies
  assign gates first come, first served, so when gates are the bottleneck they perform alike;
  the optimizer only changes how crews and vehicles are dispatched.
- Private, cargo, military, police and small-propeller flights are listed but never enter.
- No airline schedule is connected, so each simulated aircraft gets an assumed scheduled
  departure; delay figures on the pier are simulated, not real airline delays.
- OpenSky data is for research and non-commercial use. Map tiles © OpenStreetMap contributors.
- Educational prototype: it never issues instructions to aircraft or connects to operational systems.

## Tests

    ~/anaconda3/bin/python -m unittest discover -s tests -v
