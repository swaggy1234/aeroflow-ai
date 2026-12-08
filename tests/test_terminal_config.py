"""Configurable simulated terminal: validation, admission of real landings, queueing, per-visitor runs."""
import unittest

from aeroflow.live.config import LiveConfig
from aeroflow.live.livesim import DEFAULT_SIM, LiveSim, normalize_config
from aeroflow.live.tracker import commercial

T0 = 1_796_000_000.0


def sim_with(n=12, spacing_s=120, **kw):
    s = LiveSim(LiveConfig(), train=False, **kw)        # FCFS only: fast, no model needed
    s.set_origin(T0 - 6 * 3600)
    for i in range(n):
        s.add_landing({"icao24": f"{0xa00000 + i:06x}", "callsign": f"JBU{100 + i}", "t_utc": T0 - 3 * 3600 + i * spacing_s})
    return s


class TestConfig(unittest.TestCase):
    def test_defaults_and_clamping(self):
        self.assertEqual(normalize_config(None), DEFAULT_SIM)
        c = normalize_config({"gates": 999, "wide_gates": -3, "resources": {"tug": 0, "fuel": "x"}, "admission": "evil",
                              "include": ["A1B2C3", "<b>", 5], "buffer_narrow": [90, 40], "extra": 1})
        self.assertEqual(c["gates"], 60)
        self.assertEqual(c["wide_gates"], 0)
        self.assertEqual(c["resources"]["tug"], 1, "zero crews would deadlock the simulation")
        self.assertEqual(c["resources"]["fuel"], DEFAULT_SIM["resources"]["fuel"])
        self.assertEqual(c["admission"], "all")
        self.assertEqual(c["include"], ["a1b2c3"])
        self.assertEqual(c["buffer_narrow"], [40, 90])
        self.assertNotIn("extra", c)
        self.assertLessEqual(normalize_config({"gates": 4, "wide_gates": 9})["wide_gates"], 4)


class TestCommercial(unittest.TestCase):
    def test_filter(self):
        self.assertTrue(commercial("JBU1136")[0])
        self.assertTrue(commercial("RPA5805")[0])
        for cs in ("N123AB", "FDX12", "KAP811", "EJA745", "", "BOSP97"):
            self.assertFalse(commercial(cs)[0], cs)

    def test_ineligible_landings_never_enter(self):
        s = sim_with(0)
        s.add_landing({"icao24": "abcdef", "callsign": "N123AB", "t_utc": T0 - 600})
        s.add_landing({"icao24": "abcde0", "callsign": "UPS9", "t_utc": T0 - 600})
        s.rebuild(T0)
        snap = s.snapshot(T0)
        self.assertEqual((snap["landings_total"], snap["landings_eligible"], snap["landings_admitted"]), (2, 0, 0))


class TestAdmissionAndQueue(unittest.TestCase):
    def test_modes(self):
        s = sim_with(12)
        all_id = s.default_id
        sel = s.set_config({"admission": "selected", "include": ["a00001", "a00003"]})
        exc = s.set_config({"admission": "all", "exclude": ["a00000"]})
        nth = s.set_config({"admission": "every_n", "every_n": 3})
        s.rebuild(T0)
        n = {k: s.snapshot(T0, k)["landings_admitted"] for k in (all_id, sel, exc, nth)}
        self.assertEqual((n[all_id], n[sel], n[exc]), (12, 2, 11))
        self.assertLess(n[nth], 12)

    def test_excess_aircraft_wait_in_a_queue(self):
        s = sim_with(10, spacing_s=30)                    # 10 arrivals in 5 minutes
        one = s.set_config({"gates": 2, "wide_gates": 0})
        s.rebuild(T0 - 3 * 3600 + 15 * 60)
        c = s.snapshot(T0 - 3 * 3600 + 15 * 60, one)["policies"]["fcfs"]["counters"]
        self.assertGreaterEqual(c["holding"], 7)
        self.assertGreater(c["gate_wait_mean_min"], 0)
        big = s.snapshot(T0 - 3 * 3600 + 15 * 60)["policies"]["fcfs"]["counters"]
        self.assertEqual(big["holding"], 0)

    def test_window_drops_old_landings(self):
        s = sim_with(3)
        s.add_landing({"icao24": "b00000", "callsign": "DAL1", "t_utc": T0 - 7 * 3600})
        s.rebuild(T0)
        self.assertEqual(s.snapshot(T0)["landings_admitted"], 3)

    def test_runs_are_per_config_and_default_survives_eviction(self):
        s = sim_with(2, max_runs=3)
        ids = [s.set_config({"gates": g}) for g in (5, 6, 7, 8)]
        self.assertIn(s.default_id, s.runs)
        self.assertNotIn(ids[0], s.runs)
        self.assertEqual(s.touch(ids[0]), s.default_id, "an evicted id falls back to the default terminal")
        self.assertEqual(s.set_config({"gates": 8}), ids[3], "identical settings share one run")

    def test_new_landing_marks_runs_dirty(self):
        s = sim_with(2)
        s.rebuild(T0)
        self.assertFalse(s.runs[s.default_id]["dirty"])
        s.add_landing({"icao24": "c00000", "callsign": "UAL5", "t_utc": T0 - 60})
        self.assertTrue(s.runs[s.default_id]["dirty"])
        self.assertFalse(s.add_landing({"icao24": "c00000", "callsign": "UAL5", "t_utc": T0 - 30}), "duplicate landing")


if __name__ == "__main__":
    unittest.main()
