"""Part 1: tracker rules and full-frame replay."""
import json, os, tempfile, unittest

from aeroflow.live.config import LiveConfig
from aeroflow.live.feeds import DemoFeed, ReplayFeed, load_frames
from aeroflow.live.opensky import parse_states
from aeroflow.live.tracker import AIRLINES, REGIONAL, SMALL_PROP, Tracker, haversine_km


def sv(icao, lat, lon, alt, ground, t, vr=-4.0, trk=0.0, cs="JBU123"):
    return [icao, cs + "  ", "United States", t, t, lon, lat, alt, ground, 70.0, trk, vr, None, alt, None, False, 0, 0]


def demo_frames(hours=3.0, step=30.0, t0=1_800_000_000.0):
    """SYNTHETIC frames from DemoFeed (tests only)."""
    cfg = LiveConfig()
    feed = DemoFeed(cfg, start=t0)
    out = []
    t = t0
    while t < t0 + hours * 3600:
        feed.now = (lambda tt: (lambda: tt))(t)
        p, _ = feed.fetch()
        out.append({"fetched_utc": t, "payload": p})
        t += step
    return out


def write_jsonl(path, frames):
    with open(path, "w", encoding="utf-8") as f:
        for fr in frames:
            f.write(json.dumps(fr) + "\n")


class TestTrackerRules(unittest.TestCase):
    def setUp(self):
        self.cfg = LiveConfig()
        self.lat0, self.lon0 = self.cfg.airport_lat, self.cfg.airport_lon

    def test_landing_detected_when_previous_fix_was_approach_at_30km(self):
        tr = Tracker(self.cfg)
        lat = self.lat0 - 0.27                       # ~30 km due south, heading north, descending
        self.assertGreater(haversine_km(lat, self.lon0, self.lat0, self.lon0), 25)
        tr.update(parse_states({"states": [sv("b1", lat, self.lon0, 1500, False, 100, vr=-5, trk=0)]}), 100)
        self.assertEqual(tr.tracks["b1"].status, "approach")
        ev = tr.update(parse_states({"states": [sv("b1", self.lat0, self.lon0, None, True, 340)]}), 340)
        self.assertEqual([e["kind"] for e in ev], ["landing"])

    def test_far_en_route_fix_then_ground_is_not_a_landing(self):
        tr = Tracker(self.cfg)
        lat = self.lat0 - 0.27                       # 30 km out but cruising away (en route)
        tr.update(parse_states({"states": [sv("b2", lat, self.lon0, 3000, False, 100, vr=0, trk=180)]}), 100)
        ev = tr.update(parse_states({"states": [sv("b2", self.lat0, self.lon0, None, True, 340)]}), 340)
        self.assertEqual(ev, [])

    def test_departure_detected_when_climbing_up_to_45km(self):
        tr = Tracker(self.cfg)
        tr.update(parse_states({"states": [sv("b3", self.lat0, self.lon0, None, True, 100)]}), 100)
        lat = self.lat0 + 0.3                        # ~33 km north, climbing away
        ev = tr.update(parse_states({"states": [sv("b3", lat, self.lon0, 4000, False, 340, vr=8, trk=0)]}), 340)
        self.assertEqual([e["kind"] for e in ev], ["departure"])

    def test_events_alternate_and_a_second_visit_is_detected(self):
        tr = Tracker(self.cfg)
        seq = [(sv("b4", self.lat0 - 0.05, self.lon0, 400, False, 0), 0),
               (sv("b4", self.lat0, self.lon0, None, True, 60), 60),
               (sv("b4", self.lat0, self.lon0, None, True, 90), 90),
               (sv("b4", self.lat0 + 0.05, self.lon0, 600, False, 600, vr=8), 600),
               (sv("b4", self.lat0 - 0.05, self.lon0, 400, False, 1200), 1200),
               (sv("b4", self.lat0, self.lon0, None, True, 1260), 1260)]
        kinds = []
        for s, t in seq:
            kinds += [e["kind"] for e in tr.update(parse_states({"states": [s]}), t)]
        self.assertEqual(kinds, ["landing", "departure", "landing"])

    def test_transition_across_a_data_gap_is_not_timed(self):
        tr = Tracker(self.cfg)
        tr.update(parse_states({"states": [sv("b5", self.lat0 - 0.05, self.lon0, 400, False, 0)]}), 0)
        ev = tr.update(parse_states({"states": [sv("b5", self.lat0, self.lon0, None, True, 3 * 3600)]}), 3 * 3600)
        self.assertEqual(ev, [])

    def test_new_airline_codes(self):
        for k in ("KAP", "POE", "ASH", "QXE", "GTI", "ATN", "ABX"):
            self.assertIn(k, AIRLINES)
        self.assertIn("RPA", REGIONAL)
        self.assertEqual(SMALL_PROP, {"KAP"})


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.frames = demo_frames(hours=3.0)
        half = len(self.frames) // 2
        write_jsonl(os.path.join(self.tmp.name, "synthetic_a.jsonl"), self.frames[: half + 5])  # overlap
        write_jsonl(os.path.join(self.tmp.name, "synthetic_b.jsonl"), self.frames[half:])

    def tearDown(self):
        self.tmp.cleanup()

    def landings_every_frame(self):
        tr, out = Tracker(LiveConfig()), []
        for fr in self.frames:
            out += [(e["kind"], e["icao24"], e["t_utc"]) for e in tr.update(parse_states(fr["payload"]), fr["fetched_utc"])]
        return out

    def test_folder_and_glob_load_with_dedup_and_order(self):
        for p in (self.tmp.name, os.path.join(self.tmp.name, "synthetic_*.jsonl")):
            frames, info = load_frames(p)
            self.assertEqual(len(frames), len(self.frames))
            ts = [f["fetched_utc"] for f in frames]
            self.assertEqual(ts, sorted(ts))
            self.assertEqual(len(info["files"]), 2)

    def test_fast_replay_detects_same_events_as_every_frame(self):
        expected = self.landings_every_frame()
        self.assertTrue(any(k == "landing" for k, _, _ in expected))
        rf = ReplayFeed(self.tmp.name, speed=1000)
        tr, got = Tracker(LiveConfig()), []
        now = rf.t0_rec
        while rf.next < len(rf.frames):
            now += 1000.0                             # one wall-second per poll at 1000x
            batch, meta = rf.fetch_batch(now)
            for t, p in batch:
                got += [(e["kind"], e["icao24"], e["t_utc"]) for e in tr.update(parse_states(p), t)]
        self.assertEqual(got, expected)
        self.assertIn("recorded_until", meta)

    def test_latest_frame_only_would_miss_landings_at_1000x(self):
        """Documents why fetch_batch exists."""
        rf = ReplayFeed(self.tmp.name, speed=1000)
        tr, got = Tracker(LiveConfig()), []
        now = rf.t0_rec
        while now < rf.t_end:
            now += 1000.0
            rf.now = (lambda tt: (lambda: tt))(now)
            p, _ = rf.fetch()
            got += [e for e in tr.update(parse_states(p), now) if e["kind"] == "landing"]
        self.assertLess(len(got), sum(k == "landing" for k, _, _ in self.landings_every_frame()))


if __name__ == "__main__":
    unittest.main()
