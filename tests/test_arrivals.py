"""Arrival register: deduplication, edge cases and the per-aircraft Monte Carlo."""
import unittest

import numpy as np

from aeroflow.live import arrivals
from aeroflow.live.config import LiveConfig

T0 = 1_796_000_000.0


class TestRegister(unittest.TestCase):
    def setUp(self):
        self.r = arrivals.ArrivalRegister(LiveConfig())

    def test_repeated_ground_signals_are_one_arrival(self):
        self.assertIsNotNone(self.r.on_landing("abc123", "JBU1", T0, "A320"))
        self.assertIsNone(self.r.on_landing("abc123", "JBU1", T0 + 300, "A320"))
        self.assertEqual(len(self.r.events), 1)
        self.assertEqual(next(iter(self.r.events.values()))["duplicates"], 1)

    def test_missing_id_is_skipped_not_invented(self):
        self.assertIsNone(self.r.on_landing("", "JBU1", T0))
        self.assertEqual(self.r.events, {})

    def test_departure_records_observed_ground_time_and_allows_a_new_arrival(self):
        self.r.on_landing("abc123", "JBU1", T0, "A320")
        self.r.on_departure("abc123", T0 + 50 * 60)
        ev = next(iter(self.r.events.values()))
        self.assertEqual((ev["state"], ev["observed_ground_min"]), ("departed", 50.0))
        self.assertIsNotNone(self.r.on_landing("abc123", "JBU2", T0 + 55 * 60, "A320"))
        self.assertEqual(len(self.r.events), 2)

    def test_departure_without_arrival_is_ignored(self):
        self.r.on_departure("zzz999", T0)
        self.assertEqual(self.r.events, {})

    def test_on_ground_at_start_and_lost_from_feed(self):
        ac = {"icao24": "def456", "callsign": "DAL5", "status": "ground_airport", "landed_utc": None,
              "typecode": "B738", "age_s": 0}
        self.r.observe([ac], T0)
        ev = next(iter(self.r.events.values()))
        self.assertEqual((ev["landing_kind"], ev["category"]), ("on_ground_at_start", "b737"))
        self.r.observe([], T0 + arrivals.LOST_S + 60)
        self.assertEqual(ev["state"], "lost")

    def test_aircraft_passing_overhead_is_not_an_arrival(self):
        self.r.observe([{"icao24": "aaa111", "callsign": "UAL9", "status": "overflight", "age_s": 0}], T0)
        self.assertEqual(self.r.events, {})

    def test_typecode_backfill_changes_category(self):
        self.r.on_landing("abc123", "N123AB", T0, None)
        ev = next(iter(self.r.events.values()))
        self.assertEqual(ev["category"], "generic_narrow")
        self.r.observe([{"icao24": "abc123", "typecode": "B77W", "age_s": 0}], T0 + 60)
        self.assertEqual(ev["category"], "wide")

    def test_predicted_landing_for_an_approaching_aircraft(self):
        ac = [{"icao24": "bbb222", "callsign": "AAL7", "status": "approach", "eta_min": 5.0, "age_s": 0}]
        a = self.r.analysis_for("bbb222", ac, T0)
        self.assertEqual(a["event"]["landing_kind"], "predicted_landing")
        self.assertAlmostEqual(a["event"]["landing_utc"], T0 + 300)
        self.assertEqual(self.r.events, {}, "a prediction is not recorded as an arrival")
        self.assertIsNone(self.r.analysis_for("bbb222", [{**ac[0], "status": "climb"}], T0))


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.r = arrivals.ArrivalRegister(LiveConfig())
        self.ev = self.r.on_landing("abc123", "JBU1", T0, "A320")

    def test_cached_and_reproducible(self):
        a1 = self.r.analysis(self.ev["key"], 60)
        self.assertEqual(len(self.r.cache), 1)
        a2 = self.r.analysis(self.ev["key"], 45)
        self.assertEqual(len(self.r.cache), 1, "changing the target reuses the cached runs")
        self.assertEqual(a1["parallel"]["mean"], a2["parallel"]["mean"])
        self.assertGreater(a2["parallel"]["p_exceed_target"], a1["parallel"]["p_exceed_target"])

    def test_summary_is_consistent(self):
        a = self.r.analysis(self.ev["key"], 60)
        p = a["parallel"]
        self.assertLessEqual(p["p50"], p["p90"])
        self.assertLessEqual(p["p90"], p["p95"])
        self.assertGreaterEqual(a["sequential"]["mean"], p["mean"], "parallel can never be slower than sequential")
        self.assertLess(a["ready_utc"]["p50"], a["ready_utc"]["p95"])
        crit = a["criticality"]                   # criticality index: share of runs a task is on the critical path
        self.assertTrue(all(0 <= v <= 1 for v in crit.values()))
        self.assertEqual(max(crit.values()), 1.0, "the final task is on every critical path")
        self.assertIn("assumed", a["provenance"])

    def test_sequential_matches_the_analytic_mean(self):
        sim = arrivals.simulate_aircraft(self.r.params, "a320", seed=7, n=20000)
        ref = sim["analytic_reference"]
        self.assertAlmostEqual(float(np.mean(sim["seq"])), ref["mean"], delta=0.03 * ref["mean"])

    def test_summarize_exceedance(self):
        s = arrivals.summarize(np.arange(100, dtype=float), 89.5)
        self.assertAlmostEqual(s["p_exceed_target"], 0.10)


if __name__ == "__main__":
    unittest.main()
