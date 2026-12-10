"""AeroFlow live mode: real aircraft around Logan + simulated ground operations.

    python -m aeroflow.live.server                    # live OpenSky (records every frame)
    python -m aeroflow.live.server --replay data/recordings/bos_....jsonl
    python -m aeroflow.live.server --demo --speed 10  # synthetic, works offline

Then open http://127.0.0.1:8765 . Credentials stay on this machine (.env); the browser
only ever receives processed data. The page always shows which mode is running.
"""
from __future__ import annotations

import argparse
import gzip
from urllib.parse import parse_qs
import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# The model is used from worker threads; multi-threaded OpenMP (scikit-learn) can deadlock there on macOS.
os.environ.setdefault("OMP_NUM_THREADS", "1")

from .config import LiveConfig
from .feeds import DemoFeed, LiveFeed, ReplayFeed
from .livesim import SCENARIOS, LiveSim, normalize_config, scenario_config
from .arrivals import ArrivalRegister, load_params
from .observed import observed_digest
from .opensky import parse_states
from .tracker import Tracker

STATIC = os.path.join(os.path.dirname(__file__), "static")
REPORTS = "reports"                     # where history.py writes its results (relative to the project)
SNAPSHOT = os.path.join("docs", "observed.json")   # saved copy shipped with the website / hosted app
EMPIRICAL = os.path.join("docs", "empirical.json")  # BTS summary, see aeroflow/empirical


def observed_or_snapshot() -> dict:
    """Reports on this machine if any, otherwise the saved snapshot (labelled as such on the page)."""
    d = observed_digest(REPORTS)
    if not d["sources"] and os.path.exists(SNAPSHOT):
        with open(SNAPSHOT, encoding="utf-8") as f:
            d = json.load(f)
    return d


class LiveState:
    def __init__(self, cfg, feed, sim: LiveSim):
        self.cfg, self.feed, self.sim = cfg, feed, sim
        self.arrivals = ArrivalRegister(cfg)
        self.tracker = Tracker(cfg)
        self.lock = threading.Lock()
        self.status = {"mode": feed.mode, "source": getattr(feed, "source", None), "source": getattr(feed, "source", None), "last_ok_utc": None, "last_attempt_utc": None, "error": None,
                       "credits_remaining": None, "authenticated": cfg.authenticated, "polls": 0,
                       "interval_s": feed.interval}
        self.sim.set_origin(feed.now())

    def poll_once(self) -> None:
        now = self.feed.now()
        try:
            if hasattr(self.feed, "fetch_batch"):
                batch, meta = self.feed.fetch_batch()          # replay: every frame, in order
            else:
                payload, meta = self.feed.fetch()
                batch = [] if payload is None else [(now, payload)]
        except Exception as e:
            batch, meta = [], {"error": f"{type(e).__name__}: {e}"}
        with self.lock:
            self.status["last_attempt_utc"] = now
            self.status["error"] = meta.get("error")
            self.status["credits_remaining"] = meta.get("credits_remaining", self.status["credits_remaining"])
            if "source" in meta:
                self.status["source"] = meta["source"]
            for k in ("recording", "file", "recorded_at", "recorded_until"):
                if k in meta:
                    self.status[k] = meta[k]
            for t_frame, payload in batch:
                self._ingest(t_frame, payload)

    def _ingest(self, t_frame: float, payload: dict) -> None:
        """Feed one frame to the tracker at its own timestamp (caller holds the lock)."""
        self.status["last_ok_utc"] = t_frame
        self.status["polls"] += 1
        self.status["feed_time_utc"] = payload.get("time")
        for ev in self.tracker.update(parse_states(payload), t_frame):
            tr = self.tracker.tracks.get(ev["icao24"])
            if ev["kind"] == "landing":
                self.arrivals.on_landing(ev["icao24"], ev["callsign"], ev["t_utc"],
                                         (tr.last or {}).get("typecode") if tr else None)
            else:
                self.arrivals.on_departure(ev["icao24"], ev["t_utc"])
            if ev["kind"] == "landing":
                try:
                    self.sim.add_landing({**ev, "typecode": (tr.last or {}).get("typecode") if tr else None})
                except Exception:
                    traceback.print_exc()
        try:
            for ev in self.arrivals.observe(self.tracker.aircraft(t_frame), t_frame):
                # real aircraft already on the ground when tracking began: they enter the simulated
                # terminal at their first sighting (their real landing time is unknown)
                self.sim.add_landing({"icao24": ev["icao24"], "callsign": ev["callsign"], "t_utc": ev["landing_utc"],
                                      "typecode": ev["typecode"], "on_ground_at_start": True})
        except Exception:
            traceback.print_exc()

    def loop(self) -> None:
        while True:
            self.poll_once()
            time.sleep(self.feed.interval)

    def sim_loop(self) -> None:
        """Re-simulate terminals whose landings or settings changed, outside any web request. At most
        once every SIM_REBUILD_S seconds (the hosted server has a tenth of a CPU), and every 10 minutes
        anyway so the time window slides."""
        every = float(os.environ.get("SIM_REBUILD_S", 15))
        last_slide = time.time()
        while True:
            try:
                if time.time() - last_slide > 600:
                    self.sim.mark_all_dirty(live_only=True)
                    last_slide = time.time()
                t0 = time.time()
                self.sim.rebuild_dirty(self.feed.now())
                spent = time.time() - t0
            except Exception:
                traceback.print_exc()
                spent = 0.0
            time.sleep(max(every, 2 * spent))       # self-throttle: never more than a third of the CPU

    def snapshot(self, sim_id=None) -> dict:
        with self.lock:
            now = self.feed.now()
            out = {"now_utc": now, "airport": {"code": self.cfg.airport, "lat": self.cfg.airport_lat,
                                               "lon": self.cfg.airport_lon, "tz": self.cfg.tz},
                    "status": dict(self.status), "aircraft": self.tracker.aircraft(now),
                    "events": self.tracker.events[-40:]}
        try:
            out["sim"] = self.sim.snapshot(now, sim_id)
        except Exception:
            traceback.print_exc()
            out["sim"] = {"ready": False}
        return out


def make_handler(state: LiveState):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str):
            if len(body) > 1024 and "gzip" in (self.headers.get("Accept-Encoding") or ""):
                body = gzip.compress(body, 5)              # ~10x smaller: saves the host's bandwidth
                gz = True
            else:
                gz = False
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            if gz:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            # read-only public data: let the GitHub Pages copy of the pages call this API
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _file(self, name: str, ctype: str):
            with open(os.path.join(STATIC, name), "rb") as f:
                self._send(200, f.read(), ctype)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/sim":
                # just the simulated terminal at simulation minute `at` (accelerated playback)
                q = parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
                try:
                    at = float(q["at"][0]) if "at" in q else None
                except ValueError:
                    at = None
                now = state.feed.now()
                try:
                    body = {"now_utc": now, "sim": state.sim.snapshot(now, q.get("sim", [None])[0], at)}
                except Exception:
                    traceback.print_exc()
                    body = {"now_utc": now, "sim": {"ready": False}}
                self._send(200, json.dumps(body, default=float).encode(), "application/json")
            elif path.startswith("/api/state"):
                q = parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
                body = state.snapshot(q.get("sim", [None])[0])
                self._send(200, json.dumps(body, default=float).encode(), "application/json")
            elif path == "/api/observed":
                self._send(200, json.dumps(observed_or_snapshot(), default=float).encode(), "application/json")
            elif path in ("/api/arrivals", "/api/analysis"):
                q = parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
                target = q.get("target", [None])[0]
                try:
                    target = None if target is None else min(240.0, max(10.0, float(target)))
                except ValueError:
                    target = None
                with state.lock:
                    now = state.feed.now()
                    if path == "/api/arrivals":
                        body = {"now_utc": now, "target_min": target or state.arrivals.target,
                                "arrivals": state.arrivals.summaries(target)}
                    else:
                        body = state.arrivals.analysis_for(q.get("icao24", [""])[0], state.tracker.aircraft(now),
                                                           now, target) or {"error": "no arrival analysis for this aircraft"}
                self._send(200, json.dumps(body, default=float).encode(), "application/json")
            elif path == "/empirical.json":                  # BTS summary (real historical flights), built by aeroflow.empirical
                try:
                    with open(EMPIRICAL, "rb") as f:
                        self._send(200, f.read(), "application/json")
                except OSError:
                    self._send(404, b"no BTS summary", "text/plain")
            elif path == "/task_params.json":
                self._send(200, json.dumps(load_params(), default=float).encode(), "application/json")
            elif path == "/healthz":
                self._send(200, b"ok", "text/plain")
            elif path in ("/", "/index.html"):
                self._file("live.html", "text/html; charset=utf-8")
            elif path in ("/montecarlo", "/montecarlo.html"):
                self._file("montecarlo.html", "text/html; charset=utf-8")
            elif path == "/mc_engine.js":
                self._file("mc_engine.js", "text/javascript; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_OPTIONS(self):                                  # CORS preflight for the POST below
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "86400")
            self.end_headers()

        def do_POST(self):
            """Settings of a simulated terminal. Each distinct configuration is its own run, so one
            visitor's settings never change what another visitor sees."""
            if self.path.split("?", 1)[0] != "/api/sim/config":
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            if n > 20000:
                return self._send(413, b"too large", "text/plain")
            try:
                d = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, b"bad JSON", "text/plain")
            if isinstance(d, dict) and d.get("use_scenario") in SCENARIOS:
                src = d.get("source") if d.get("source") in ("live", "demo", "recorded") else "live"
                d = scenario_config(d["use_scenario"], src, normalize_config(d.get("base")))
            cid = state.sim.set_config(d)
            body = {"id": cid, "config": state.sim.runs[cid]["cfg"] if cid in state.sim.runs else None}
            self._send(200, json.dumps(body).encode(), "application/json")
    return H


def keep_awake() -> None:
    """Render's free plan sleeps after 15 min without requests, which would stop the polling.
    With KEEPALIVE=1 the server requests its own public /healthz every 10 min (Render sets
    RENDER_EXTERNAL_URL). One service running all month stays inside the free 750 hours."""
    base = os.environ.get("RENDER_EXTERNAL_URL") or os.environ.get("PUBLIC_URL")
    if os.environ.get("KEEPALIVE") != "1" or not base:
        return

    def run():
        import urllib.request
        while True:
            time.sleep(600)
            try:
                urllib.request.urlopen(base.rstrip("/") + "/healthz", timeout=30).read()
            except Exception as e:
                print(f"keep-awake ping failed: {e}", flush=True)
    threading.Thread(target=run, daemon=True).start()
    print(f"Keep-awake: pinging {base}/healthz every 10 min", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="AeroFlow live mode")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--demo", action="store_true", help="synthetic aircraft, no internet needed")
    g.add_argument("--replay", metavar="FILE", help="replay a recording from data/recordings/")
    ap.add_argument("--speed", type=float, default=1.0, help="clock speed for --demo / --replay")
    ap.add_argument("--no-record", action="store_true", help="do not record live frames")
    a = ap.parse_args(argv)
    cfg = LiveConfig.from_env()
    if a.demo:
        cfg.sample_one_in = 1          # synthetic traffic is light: every demo landing goes to the pier
        feed = DemoFeed(cfg, speed=a.speed)
    elif a.replay:
        feed = ReplayFeed(a.replay, speed=a.speed)
    else:
        feed = LiveFeed(cfg, record=not a.no_record)
        if cfg.feed == "adsbfi":
            print(f"Live feed: adsb.fi open data (polling every {int(feed.interval)} s).")
        elif not cfg.authenticated:
            print("No OpenSky credentials found: running ANONYMOUS (400 credits/day, polling every "
                  f"{int(cfg.anon_poll_seconds)} s). Add OPENSKY_CLIENT_ID/SECRET to .env for 30 s updates.")
    print("Training the task-duration model on synthetic data (a few seconds)...")
    sim = LiveSim(cfg, commercial_only=not a.demo)
    state = LiveState(cfg, feed, sim)
    threading.Thread(target=state.loop, daemon=True).start()
    threading.Thread(target=state.sim_loop, daemon=True).start()
    keep_awake()
    srv = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(state))
    print(f"AeroFlow live [{feed.mode}] -> http://{cfg.host}:{cfg.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
