"""Live-mode configuration. Secrets come from environment variables or a local .env file,
never from the browser. Copy .env.example to .env and fill in your OpenSky API client."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


def load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class LiveConfig:
    # Boston Logan airport reference point (FAA: 42-21-47.1 N, 071-00-23.4 W)
    airport: str = "BOS"
    airport_lat: float = 42.36308
    airport_lon: float = -71.00650
    tz: str = "America/New_York"
    # 1.5 x 2.0 degree box = 3 square degrees -> cheapest OpenSky credit band
    lamin: float = 41.60
    lamax: float = 43.10
    lomin: float = -72.00
    lomax: float = -70.00
    client_id: str = ""
    client_secret: str = ""
    poll_seconds: float = 30.0          # authenticated: 30 s ~ 2,880 credits/day (limit 4,000)
    anon_poll_seconds: float = 240.0    # anonymous: 400 credits/day -> about every 4 minutes
    sample_one_in: int = 8              # 1 in N real landings is handed to the simulated pier
    taxi_in_min: float = 6.0            # assumption: landing -> in-block
    host: str = "127.0.0.1"             # HOST=0.0.0.0 on a hosting platform
    feed: str = "opensky"               # "opensky" or "adsbfi" (FEED=...); the hosted copy uses adsbfi
    port: int = 8765
    aircraft_db_csv: str = ""           # optional CSV with columns icao24,typecode
    record_dir: str = "data/recordings"

    @classmethod
    def from_env(cls) -> "LiveConfig":
        load_dotenv()
        c = cls()
        c.client_id = os.environ.get("OPENSKY_CLIENT_ID", "")
        c.client_secret = os.environ.get("OPENSKY_CLIENT_SECRET", "")
        cred = os.environ.get("OPENSKY_CREDENTIALS_JSON", "credentials.json")
        if not (c.client_id and c.client_secret) and os.path.exists(cred):
            d = json.load(open(cred, encoding="utf-8"))
            c.client_id = d.get("clientId") or d.get("client_id") or ""
            c.client_secret = d.get("clientSecret") or d.get("client_secret") or ""
        c.poll_seconds = float(os.environ.get("POLL_SECONDS", c.poll_seconds))
        c.sample_one_in = max(1, int(os.environ.get("SAMPLE_ONE_IN", c.sample_one_in)))
        c.port = int(os.environ.get("PORT", c.port))
        c.host = os.environ.get("HOST", c.host)
        c.feed = os.environ.get("FEED", c.feed).strip().lower()
        c.aircraft_db_csv = os.environ.get("AIRCRAFT_DB_CSV", "")
        return c

    @property
    def authenticated(self) -> bool:
        return bool(self.client_id and self.client_secret)
