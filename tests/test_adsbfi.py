"""adsb.fi -> OpenSky state-vector conversion, and the hosted-server helpers."""
import json
import os
import tempfile
import unittest

from aeroflow.live import adsbfi, server
from aeroflow.live.config import LiveConfig
from aeroflow.live.opensky import parse_states
from aeroflow.live.tracker import Tracker

NOW = 1_796_000_000.0


def ac(**kw):
    a = {"hex": "a1b2c3", "flight": "JBU401  ", "lat": 42.36, "lon": -71.0, "alt_baro": 1000, "gs": 100.0,
         "track": 90.0, "baro_rate": -700, "seen": 1.0, "seen_pos": 2.0, "t": "A320", "category": "A3"}
    a.update(kw)
    return a


class TestConversion(unittest.TestCase):
    def test_units_and_fields(self):
        s = parse_states({"states": [adsbfi.to_state(ac(), NOW)]})[0]
        self.assertEqual((s["icao24"], s["callsign"], s["typecode"]), ("a1b2c3", "JBU401", "A320"))
        self.assertAlmostEqual(s["baro_altitude"], 304.8)
        self.assertAlmostEqual(s["velocity"], 51.4444, places=3)
        self.assertAlmostEqual(s["vertical_rate"], -3.556, places=3)
        self.assertEqual(s["last_contact"], NOW - 1.0)
        self.assertEqual(s["category"], 4)
        self.assertFalse(s["on_ground"])

    def test_ground_and_missing_values(self):
        s = parse_states({"states": [adsbfi.to_state(ac(alt_baro="ground", gs=None, hex="~ABC123"), NOW)]})[0]
        self.assertTrue(s["on_ground"])
        self.assertIsNone(s["baro_altitude"])
        self.assertIsNone(s["velocity"])
        self.assertEqual(s["icao24"], "abc123")
        self.assertIsNone(adsbfi.to_state(ac(lat=None), NOW), "no position: dropped, never invented")

    def test_opensky_states_still_parse_without_typecode(self):
        sv = ["abc", "DAL1 ", "US", NOW, NOW, -71.0, 42.36, 300.0, False, 50.0, 90.0, -3.0, None, 310.0,
              "1200", False, 0, 4]
        self.assertIsNone(parse_states({"states": [sv]})[0]["typecode"])

    def test_tracker_detects_a_landing_from_adsbfi_frames(self):
        tr, events = Tracker(LiveConfig()), []
        for i, (alt, gs) in enumerate([(1500, 140), (600, 130), ("ground", 60)]):
            st = adsbfi.to_state(ac(alt_baro=alt, gs=gs, lat=42.37 - 0.004 * (2 - i), lon=-71.0, seen=0), NOW + 30 * i)
            events += tr.update(parse_states({"states": [st]}), NOW + 30 * i)
        self.assertEqual([e["kind"] for e in events], ["landing"])
        self.assertEqual(tr.aircraft(NOW + 60)[0]["typecode"], "A320")


class TestHostedHelpers(unittest.TestCase):
    def test_env_selects_feed_and_host(self):
        old = {k: os.environ.get(k) for k in ("FEED", "HOST")}
        try:
            os.environ.update(FEED="adsbfi", HOST="0.0.0.0")
            c = LiveConfig.from_env()
            self.assertEqual((c.feed, c.host), ("adsbfi", "0.0.0.0"))
        finally:
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_observed_falls_back_to_the_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            snap = os.path.join(d, "observed.json")
            with open(snap, "w") as f:
                json.dump({"sources": [{"name": "x"}], "snapshot_local": "Dec 08"}, f)
            old = (server.REPORTS, server.SNAPSHOT)
            server.REPORTS, server.SNAPSHOT = os.path.join(d, "no_reports"), snap
            try:
                self.assertEqual(server.observed_or_snapshot()["snapshot_local"], "Dec 08")
            finally:
                server.REPORTS, server.SNAPSHOT = old


if __name__ == "__main__":
    unittest.main()
