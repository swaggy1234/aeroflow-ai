"""Part 3/4: history analysis on a SYNTHETIC 2-day recording built from DemoFeed.

The recording is written to a temporary directory and deleted afterwards; it never goes
into data/recordings.
"""
import hashlib
import json
import os
import re
import tempfile
import unittest

from aeroflow.live import history as H
from aeroflow.live.config import LiveConfig
from aeroflow.live.feeds import DemoFeed

T0 = 1_796_000_000.0        # a fixed synthetic start time


def write_synthetic_recording(path, hours=48.0, step=60.0, t0=T0, drop=None):
    """SYNTHETIC DemoFeed frames, one JSON line per frame. `drop` = set of frame indices to omit (gaps)."""
    feed = DemoFeed(LiveConfig(), start=t0)
    with open(path, "w", encoding="utf-8") as f:
        i, t = 0, t0
        while t < t0 + hours * 3600:
            if not drop or i not in drop:
                feed.now = (lambda tt: (lambda: tt))(t)
                p, _ = feed.fetch()
                f.write(json.dumps({"fetched_utc": t, "payload": p}) + "\n")
            i, t = i + 1, t + step


def ev(kind, icao, t_min, cs="JBU100"):
    return {"kind": kind, "icao24": icao, "callsign": cs, "t_utc": T0 + 60 * t_min}


class TestPairing(unittest.TestCase):
    def test_pairs_and_every_exclusion_reason(self):
        events = [
            ev("landing", "a1", 0), ev("departure", "a1", 60),                 # paired, 60 min
            ev("landing", "a2", 0),                                            # no_departure_seen
            ev("landing", "a3", 0), ev("landing", "a3", 50), ev("departure", "a3", 120),  # landing->landing, then paired 70
            ev("landing", "a4", 0), ev("departure", "a4", 10),                 # ground_too_short
            ev("landing", "a5", 0), ev("departure", "a5", 600),                # long_stay
            ev("landing", "a6", 0, cs="KAP123"), ev("departure", "a6", 40, cs="KAP124"),  # small_prop
            ev("departure", "a7", 5),                                          # departure only: ignored
        ]
        pairs, excl = H.pair_turnarounds(events)
        self.assertEqual(sorted((p["icao24"], p["real_ground_min"]) for p in pairs), [("a1", 60.0), ("a3", 70.0)])
        self.assertEqual(dict(excl), {"no_departure_seen": 1, "next_event_is_landing": 1, "ground_too_short": 1,
                                      "long_stay": 1, "small_prop": 1})

    def test_boundaries_20_and_180_are_kept(self):
        pairs, excl = H.pair_turnarounds([ev("landing", "b1", 0), ev("departure", "b1", 20),
                                          ev("landing", "b2", 0), ev("departure", "b2", 180)])
        self.assertEqual(len(pairs), 2)
        self.assertEqual(sum(excl.values()), 0)

    def test_piers_are_deterministic(self):
        for icao in ("a1b2c3", "ABCDEF", "000001"):
            p = H.pier_of(icao)
            self.assertEqual(p, H.pier_of(icao))
            self.assertEqual(p, H.pier_of(icao.upper()))
            self.assertEqual(p, int(hashlib.sha256(icao.lower().encode()).hexdigest()[:8], 16) % 8)
            self.assertTrue(0 <= p < 8)

    def test_std_never_before_in_block_and_is_flagged(self):
        p = {"icao24": "c1", "callsign": "JBU1", "landed_utc": T0, "took_off_utc": T0 + 20 * 60}
        spec, extra = H.build_spec(0, p, H.origin_for(T0, "America/New_York"), {}, 6.0, 15.0)
        self.assertEqual(spec.sched_out, spec.sched_in)
        self.assertIn("real_turn_shorter_than_taxi_assumptions", extra["flags"])

    def test_regional_seats(self):
        p = {"icao24": "c2", "callsign": "RPA4569", "landed_utc": T0, "took_off_utc": T0 + 3600}
        spec, extra = H.build_spec(0, p, H.origin_for(T0, "America/New_York"), {}, 6.0, 15.0)
        self.assertTrue(50 <= spec.seats <= 76)


class TestHistoryPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        rec = os.path.join(cls.tmp.name, "recordings")
        os.makedirs(rec)
        # two files, the second with a 30-minute gap (frames 1500-1529 dropped)
        write_synthetic_recording(os.path.join(rec, "synthetic_demo_day1.jsonl"), hours=24.0)
        write_synthetic_recording(os.path.join(rec, "synthetic_demo_day2.jsonl"), hours=24.0, t0=T0 + 24 * 3600,
                                  drop=set(range(600, 630)))
        cls.out = os.path.join(cls.tmp.name, "reports", "history_report.html")
        cls.res = H.analyse(rec, cls.out, estimator=H.train_estimator(), cfg=LiveConfig())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_counts_are_consistent(self):
        s = self.res["summary"]
        self.assertGreater(s["pairs"], 100)
        self.assertEqual(s["events"]["landings"], s["pairs"] + sum(s["exclusions"].values()))
        self.assertEqual(len(self.res["flights"]), s["pairs"])
        self.assertEqual(s["exclusions"]["small_prop"], 0)

    def test_synthetic_input_is_labelled_synthetic(self):
        s = self.res["summary"]
        self.assertEqual(s["data_label"], "SYNTHETIC")
        self.assertGreater(s["synthetic_frames"], 0)
        self.assertTrue(s["headline"].startswith("SYNTHETIC TEST DATA"))
        self.assertNotIn("real turnarounds at Logan", s["headline"])

    def test_gap_is_reported(self):
        gaps = self.res["summary"]["gaps"]
        self.assertEqual(len(gaps), 1)
        self.assertAlmostEqual(gaps[0]["minutes"], 31.0, places=0)

    def test_both_policies_get_identical_specs(self):
        sims = self.res["sims"]
        self.assertEqual(set(sims["fcfs"]), set(sims["ai"]))
        for pier in sims["fcfs"]:
            a, b = sims["fcfs"][pier], sims["ai"][pier]
            self.assertEqual(set(a.ac), set(b.ac))
            for i in a.ac:
                sa, sb = a.ac[i].spec, b.ac[i].spec
                self.assertEqual((sa.flight_id, sa.pax, sa.bags, sa.sched_in, sa.sched_out, sa.actual_durations),
                                 (sb.flight_id, sb.pax, sb.bags, sb.sched_in, sb.sched_out, sb.actual_durations))

    def test_specs_rebuild_identically(self):
        sc = self.res["scenarios"]
        pairs = [{k: f[k] for k in ("icao24", "callsign", "callsign_out", "airline", "landed_utc", "took_off_utc",
                                    "real_ground_min")} for f in self.res["flights"]]
        _, sc2, _ = H.build_scenarios(pairs, "America/New_York", {})
        for pier in sc:
            self.assertEqual([s.actual_durations for s in sc[pier].aircraft],
                             [s.actual_durations for s in sc2[pier].aircraft])

    def test_no_flight_departs_before_its_std(self):
        for key, by_pier in self.res["sims"].items():
            for sim in by_pier.values():
                for a in sim.ac.values():
                    self.assertIsNotNone(a.off_block, f"{key}: {a.spec.flight_id} never left")
                    self.assertGreaterEqual(a.off_block, a.spec.sched_out - 1e-9)

    def test_flight_rows_are_self_consistent(self):
        for r in self.res["flights"]:
            self.assertTrue(1 <= r["pier"] <= 8)
            self.assertTrue(20 <= r["real_ground_min"] <= 180)
            for k in ("fcfs", "ai"):
                self.assertGreaterEqual(r[f"{k}_late_vs_real_min"], 0)

    def test_outputs_written_and_report_is_self_contained(self):
        p = self.res["paths"]
        for k in ("json", "csv", "html"):
            self.assertTrue(os.path.exists(p[k]), k)
        with open(p["html"], encoding="utf-8") as f:
            html = f.read()
        self.assertIsNone(re.search(r"https?://", html), "report must not reference any URL")
        self.assertNotIn("<link", html)
        self.assertNotRegex(html, r"<script[^>]+src=")
        self.assertIn('role="img"', html)
        self.assertIn("aria-label", html)
        self.assertIn(json.dumps(self.res["summary"]["headline"])[1:40], html)

    def test_empty_recording_still_writes_an_honest_report(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "synthetic_short.jsonl")
            write_synthetic_recording(f, hours=0.2)
            res = H.analyse(f, os.path.join(d, "r.html"), estimator=None, cfg=LiveConfig())
            self.assertEqual(res["summary"]["pairs"], 0)
            self.assertTrue(res["summary"]["headline"].startswith("SYNTHETIC TEST DATA"))
            self.assertIn("No turnarounds could be analysed", res["summary"]["headline"])


if __name__ == "__main__":
    unittest.main()
