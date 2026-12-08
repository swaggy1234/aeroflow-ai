"""Data feeds for live mode. Each one says what it is; none substitutes for another silently.

LiveFeed    real OpenSky data ("LIVE"); every good payload is also recorded to disk.
ReplayFeed  a recording made earlier ("CACHED REPLAY"), played on its original clock.
DemoFeed    synthetic aircraft for testing without internet ("SYNTHETIC DEMO").
"""
from __future__ import annotations

import glob
import json
import math
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from .opensky import OpenSkyClient


class LiveFeed:
    mode = "live"

    def __init__(self, cfg, record: bool = True):
        if cfg.feed == "adsbfi":
            from .adsbfi import AdsbFiClient
            self.client = AdsbFiClient(cfg)
            self.interval = max(5.0, cfg.poll_seconds)        # adsb.fi allows 1 request per second
        else:
            self.client = OpenSkyClient(cfg)
            self.interval = cfg.poll_seconds if cfg.authenticated else cfg.anon_poll_seconds
        self.source = getattr(cfg, "feed", "opensky")
        self.rec_path = None
        if record:
            os.makedirs(cfg.record_dir, exist_ok=True)
            self.rec_path = os.path.join(cfg.record_dir, datetime.now().strftime("bos_%Y%m%d_%H%M%S.jsonl"))

    def now(self) -> float:
        return time.time()

    def fetch(self) -> Tuple[Optional[dict], dict]:
        payload, meta = self.client.fetch()
        if payload is not None and self.rec_path:
            with open(self.rec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"fetched_utc": time.time(), "payload": payload}) + "\n")
            meta["recording"] = self.rec_path
        return payload, meta


def expand_recordings(path: str) -> List[str]:
    """A .jsonl file, a folder (every *.jsonl in it) or a glob pattern -> sorted file list."""
    if os.path.isdir(path):
        files = glob.glob(os.path.join(path, "*.jsonl"))
    elif any(c in path for c in "*?["):
        files = glob.glob(path)
    else:
        files = [path] if os.path.exists(path) else []
    return sorted(files)


def load_frames(path: str) -> Tuple[List[dict], dict]:
    """Every recorded frame from `path`, de-duplicated by fetched_utc and sorted by time.

    Unreadable lines (e.g. the last line of a file cut off when the recorder stopped) are
    skipped and counted, never repaired.
    """
    files = expand_recordings(path)
    if not files:
        raise FileNotFoundError(f"no .jsonl recordings found at {path!r}")
    by_t: Dict[float, dict] = {}
    bad = 0
    for fn in files:
        with open(fn, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    fr = json.loads(line)
                    by_t.setdefault(float(fr["fetched_utc"]), fr)
                except (ValueError, KeyError, TypeError):
                    bad += 1
    frames = [by_t[k] for k in sorted(by_t)]
    return frames, {"files": [os.path.basename(x) for x in files], "bad_lines": bad}


class ReplayFeed:
    """Recorded frames played on their original clock (optionally sped up).

    `fetch()` returns the latest frame at the replay clock. `fetch_batch()` returns every
    frame since the previous call, so a fast replay sees each recorded frame (and so infers
    the same landings) as the original real-time run.
    """
    mode = "cached_replay"

    def __init__(self, path: str, speed: float = 1.0):
        self.frames, info = load_frames(path)
        if not self.frames:
            raise ValueError("recording is empty")
        self.path, self.speed = path, speed
        self.files, self.bad_lines = info["files"], info["bad_lines"]
        self.t0_rec = self.frames[0]["fetched_utc"]
        self.t_end = self.frames[-1]["fetched_utc"]
        self.t0_wall = time.time()
        self.i = 0          # latest frame at the replay clock (fetch)
        self.next = 0       # first frame not yet handed out (fetch_batch)
        gaps = [b["fetched_utc"] - a["fetched_utc"] for a, b in zip(self.frames, self.frames[1:])]
        self.interval = max(1.0, (sorted(gaps)[len(gaps) // 2] if gaps else 30.0) / speed)

    def now(self) -> float:
        return self.t0_rec + (time.time() - self.t0_wall) * self.speed

    def _meta(self, now: float) -> dict:
        iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")
        label = self.files[0] if len(self.files) == 1 else f"{len(self.files)} recordings"
        meta = {"source": "recording", "file": label, "error": None,
                "recorded_at": iso(self.t0_rec), "recorded_until": iso(self.t_end)}
        if now > self.t_end + 120:
            meta["error"] = "end of recording reached"
        return meta

    def fetch(self):
        now = self.now()
        while self.i + 1 < len(self.frames) and self.frames[self.i + 1]["fetched_utc"] <= now:
            self.i += 1
        return self.frames[self.i]["payload"], self._meta(now)

    def fetch_batch(self, now: Optional[float] = None):
        """[(fetched_utc, payload), ...] for every frame up to the replay clock not yet returned."""
        now = self.now() if now is None else now
        out = []
        while self.next < len(self.frames) and (self.next == 0 or self.frames[self.next]["fetched_utc"] <= now):
            fr = self.frames[self.next]
            out.append((fr["fetched_utc"], fr["payload"]))
            self.next += 1
        self.i = max(self.i, self.next - 1)
        return out, self._meta(now)


class DemoFeed:
    """Synthetic arrivals and departures around the airport. Callsigns start with DEMO."""
    mode = "synthetic_demo"

    def __init__(self, cfg, speed: float = 1.0, start: Optional[float] = None):
        self.cfg, self.speed = cfg, speed
        self.t0_wall = time.time()
        self.t0 = start or time.time()
        self.interval = max(1.0, 15.0 / speed)

    def now(self) -> float:
        return self.t0 + (time.time() - self.t0_wall) * self.speed

    def _state(self, k: int, now: float):
        lat0, lon0 = self.cfg.airport_lat, self.cfg.airport_lon
        spawn = self.t0 - 1500 + k * 420                     # one arrival every 7 minutes
        dt = now - spawn
        if dt < 0:
            return None
        brg = [225, 200, 250, 300, 180][k % 5]               # approach from these bearings
        v, dist0 = 75.0, 45000.0                             # m/s, metres
        icao = f"de{k:04x}"
        if dt < dist0 / v:                                   # on approach
            d = dist0 - v * dt
            lat = lat0 + (d * math.cos(math.radians(brg))) / 111_320
            lon = lon0 + (d * math.sin(math.radians(brg))) / (111_320 * math.cos(math.radians(lat0)))
            alt = 3000.0 * d / dist0
            return [icao, f"DEMO{100 + k}", "Synthetic", now, now, lon, lat, alt, False, v,
                    (brg + 180) % 360, -alt / max(1, d / v) if d > 0 else -3.0, None, alt, None, False, 0, 0]
        ground = dt - dist0 / v
        if ground < 75 * 60:                                 # parked (ADS-B on ground)
            return [icao, f"DEMO{100 + k}", "Synthetic", now, now, lon0 + 0.004 * ((k % 6) - 3), lat0 + 0.003,
                    None, True, 0.0, 0.0, None, None, None, None, False, 0, 0]
        up = ground - 75 * 60
        if up > 600:
            return None
        d = 80.0 * up
        brg2 = 45
        lat = lat0 + (d * math.cos(math.radians(brg2))) / 111_320
        lon = lon0 + (d * math.sin(math.radians(brg2))) / (111_320 * math.cos(math.radians(lat0)))
        return [icao, f"DEMO{100 + k}", "Synthetic", now, now, lon, lat, min(9000, 8 * up), False, 80.0, brg2,
                8.0, None, None, None, False, 0, 0]

    def fetch(self):
        now = self.now()
        states = [s for k in range(0, 400) if (s := self._state(k, now)) is not None]
        return {"time": int(now), "states": states}, {"source": "synthetic", "error": None}
