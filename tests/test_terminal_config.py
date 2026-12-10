"""Configurable simulated terminal: validation, admission of real landings, queueing, per-visitor runs."""
import unittest

from aeroflow.live.config import LiveConfig
from aeroflow.live import livesim as LS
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
        self.assertEqual(c["gates"], 80)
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
        self.assertTrue(s.pinned <= set(s.runs), "default and the three demonstrations are never evicted")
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


class TestScheduleAndMetrics(unittest.TestCase):
    def test_gate_wait_counts_as_delay_and_does_not_move_the_schedule(self):
        s = sim_with(6, spacing_s=10)                     # six arrivals within a minute
        one = s.set_config({"gates": 1, "wide_gates": 0, "buffer_narrow": [60, 60]})
        s.rebuild(T0)
        sim = s.runs[one]["sims"]["fcfs"]
        for a in sim.ac.values():
            self.assertAlmostEqual(a.spec.sched_out - a.spec.arrival, 60.0, places=6,
                                   msg="departure target fixed at arrival + buffer, whatever the gate wait")
        last = max(sim.ac.values(), key=lambda a: a.in_block)
        self.assertGreater(last.in_block - last.spec.arrival, 60, "the last aircraft waited for the only gate")
        self.assertGreater(last.off_block - last.spec.sched_out, 0, "so it departs late")
        c = s.snapshot(T0, one)["policies"]["fcfs"]["counters"]
        self.assertGreater(c["dep_delay_mean_min"], 0)

    def test_measures_exist_before_anyone_departs(self):
        s = sim_with(5, spacing_s=60)
        s.rebuild(T0)
        t = s.minutes(T0 - 3 * 3600) + 25            # 25 min after the first landing
        c = s.snapshot(T0, None, at_min=t)["policies"]["fcfs"]["counters"]
        self.assertEqual(c["departed"], 0)
        self.assertGreater(c["arrived"], 0)
        self.assertGreater(c["tasks_done"], 0)
        self.assertIsNotNone(c["buffer_mean_min"])
        self.assertIsNotNone(c["resource_wait_mean_min"])
        self.assertTrue(any(v for v in c["utilisation"].values()))


class TestRecordedDay(unittest.TestCase):
    def test_real_day_uses_real_departures_as_the_schedule(self):
        s = LiveSim(LiveConfig(), train=False)
        if not s.recorded:
            self.skipTest("no recorded turnarounds on this machine")
        s.set_origin(T0)
        cid = s.set_config(LS.scenario_config("normal", "recorded"))
        s.rebuild_run(cid, T0)
        run = s.runs[cid]
        adm = run["admitted"]
        self.assertEqual(len(adm), len(s.recorded[s.recorded_day(run["cfg"])]))
        sim = run["sims"]["fcfs"]
        for a in list(sim.ac.values())[:20]:
            ev = adm[a.spec.idx]
            self.assertAlmostEqual(a.spec.sched_out, max(a.spec.arrival + 5, s.minutes(ev["real_pushback_t"])), places=6)
        c = s.snapshot(T0, cid, at_min=run["t_range"][1])["policies"]["fcfs"]["counters"]
        self.assertEqual(c["real_compared"], len(adm))
        self.assertLessEqual(c["out_by_real_time"], c["real_compared"])
        self.assertIsNotNone(c["real_ground_median_min"])


class TestModesAndScenarios(unittest.TestCase):
    def test_demo_is_reproducible_on_any_day(self):
        out = []
        for day in (0, 3):
            s = LiveSim(LiveConfig(), train=False)
            s.set_origin(T0 + day * 86400)
            cid = s.set_config(LS.scenario_config("normal", "demo"))
            s.rebuild_run(cid, T0 + day * 86400)
            sim = s.runs[cid]["sims"]["fcfs"]
            out.append([(a.spec.flight_id, round(a.spec.sched_out - a.spec.arrival, 6), round(a.off_block - a.spec.arrival, 6))
                        for a in sim.ac.values()])
        self.assertEqual(out[0], out[1])
        self.assertGreater(len(out[0]), 50)

    def test_capacity_adjusted_sampling_follows_capacity(self):
        s = sim_with(0)
        s.started = T0 - 5 * 3600
        for i in range(120):                              # 30 arrivals/h over 4 h
            s.add_landing({"icao24": f"{0xb00000 + i:06x}", "callsign": f"DAL{i}", "t_utc": T0 - 4 * 3600 + i * 120 + 1})
        big = normalize_config({"admission": "capacity"})
        small = normalize_config({"admission": "capacity", "gates": 10, "resources": {k: 4 for k in LS.RTYPES}})
        _, ib = s.admitted(big, T0)
        adm, isml = s.admitted(small, T0)
        self.assertAlmostEqual(ib["arrivals_per_hour"], 30, delta=1)
        self.assertEqual(ib["one_in"], 1, "the default terminal absorbs ~30/h")
        self.assertGreater(isml["one_in"], 1)
        self.assertLess(len(adm), 120)
        self.assertLessEqual(len(adm) / 4, isml["sustainable"]["per_hour"] * 1.6)

    def test_scenarios_are_sized_from_the_capacity_formula(self):
        n, c = (LS.sustainable_rate(LS.scenario_config(k))["per_hour"] for k in ("normal", "congestion"))
        self.assertGreaterEqual(n, LS.TYPICAL_DEMAND)
        self.assertLess(c, LS.TYPICAL_DEMAND)
        d = LS.scenario_config("disruption", "demo")
        self.assertEqual(d["gates"], LS.scenario_config("normal", "demo")["gates"])
        self.assertIsNotNone(d["disruption"])
        self.assertIsNone(LS.scenario_config("disruption", "live")["disruption"], "live shows only what really happened")
        self.assertEqual(LS.scenario_config("congestion", "demo")["gates"], LS.scenario_config("normal")["gates"],
                         "the demonstration keeps the normal terminal and raises the arrival rate")

    def test_disruption_takes_units_out_of_service(self):
        s = LiveSim(LiveConfig(), train=False)
        s.set_origin(T0)
        cid = s.set_config(LS.scenario_config("disruption", "demo"))
        s.rebuild_run(cid, T0)
        dis = s.runs[cid]["disruptions"]
        self.assertEqual({d["rtype"] for d in dis}, {"baggage", "fuel", "tug"})
        sim = s.runs[cid]["sims"]["fcfs"]
        self.assertGreater(sum(sim.unit_down_time.values()), 0)


if __name__ == "__main__":
    unittest.main()
