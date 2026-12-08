import json, os, tempfile, time, unittest
from aeroflow.live.config import LiveConfig
from aeroflow.live.opensky import OpenSkyClient, parse_states
from aeroflow.live.tracker import Tracker, sampled
from aeroflow.live.feeds import ReplayFeed, DemoFeed


def sv(icao, lat, lon, alt, ground, t, vr=-4.0, trk=45.0, cs="JBU123"):
    return [icao, cs + "  ", "United States", t, t, lon, lat, alt, ground, 70.0, trk, vr, None, alt, None, False, 0, 0]


class TestLive(unittest.TestCase):
    def setUp(self):
        self.cfg = LiveConfig()

    def test_parse_drops_rows_without_position(self):
        p = {"time": 1, "states": [sv("a1", 42.3, -71.1, 500, False, 1), ["b2", "X", "US", 1, 1, None, None] + [None] * 11]}
        s = parse_states(p)
        self.assertEqual([x["icao24"] for x in s], ["a1"])
        self.assertEqual(s[0]["callsign"], "JBU123")

    def test_parse_handles_null_states(self):
        self.assertEqual(parse_states({"time": 1, "states": None}), [])

    def test_landing_detected_only_on_air_to_ground_transition_near_airport(self):
        tr = Tracker(self.cfg)
        lat0, lon0 = self.cfg.airport_lat, self.cfg.airport_lon
        tr.update(parse_states({"states": [sv("a1", lat0 - 0.05, lon0 - 0.05, 400, False, 100)]}), 100)
        ev = tr.update(parse_states({"states": [sv("a1", lat0, lon0, None, True, 130)]}), 130)
        self.assertEqual([e["kind"] for e in ev], ["landing"])
        ev2 = tr.update(parse_states({"states": [sv("a1", lat0, lon0, None, True, 160)]}), 160)
        self.assertEqual(ev2, [])                      # no duplicate landing

    def test_aircraft_first_seen_on_ground_is_not_a_landing(self):
        tr = Tracker(self.cfg)
        ev = tr.update(parse_states({"states": [sv("a2", self.cfg.airport_lat, self.cfg.airport_lon, None, True, 10)]}), 10)
        self.assertEqual(ev, [])

    def test_ground_far_from_airport_is_not_a_landing(self):
        tr = Tracker(self.cfg)
        tr.update(parse_states({"states": [sv("a3", 42.0, -71.6, 300, False, 1)]}), 1)
        ev = tr.update(parse_states({"states": [sv("a3", 42.0, -71.6, None, True, 30)]}), 30)
        self.assertEqual(ev, [])

    def test_sampling_is_deterministic(self):
        self.assertEqual(sampled("abc123", 8), sampled("abc123", 8))
        self.assertTrue(all(sampled(x, 1) for x in ["a", "b", "c"]))

    def test_stale_positions_flagged(self):
        tr = Tracker(self.cfg)
        tr.update(parse_states({"states": [sv("a4", 42.5, -71.2, 3000, False, 0)]}), 0)
        a = tr.aircraft(now=120)[0]
        self.assertTrue(a["stale"])

    def test_failed_fetch_returns_no_data_and_an_error(self):
        c = OpenSkyClient(self.cfg, timeout=2)
        import aeroflow.live.opensky as mod
        old = mod.API
        mod.API = "http://127.0.0.1:9/nothing"        # nothing listens here
        try:
            payload, meta = c.fetch()
        finally:
            mod.API = old
        self.assertIsNone(payload)
        self.assertTrue(meta["error"])

    def test_replay_feed_plays_recording(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for i in range(3):
                f.write(json.dumps({"fetched_utc": 1000 + 30 * i, "payload": {"time": 1000 + 30 * i, "states": []}}) + "\n")
        rf = ReplayFeed(f.name, speed=1.0)
        payload, meta = rf.fetch()
        self.assertEqual(payload["time"], 1000)
        self.assertEqual(rf.mode, "cached_replay")
        os.unlink(f.name)

    def test_demo_feed_is_labelled_synthetic(self):
        d = DemoFeed(self.cfg)
        p, meta = d.fetch()
        self.assertEqual(d.mode, "synthetic_demo")
        self.assertTrue(all(s[1].startswith("DEMO") for s in p["states"]))


if __name__ == "__main__":
    unittest.main()
