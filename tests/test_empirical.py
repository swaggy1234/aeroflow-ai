"""Empirical BTS pipeline tests on a SMALL SYNTHETIC fixture (hand-written legs, not real data)."""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from aeroflow.empirical import model as M
from aeroflow.empirical import rotations as R


def leg(tail, date, fl, org, dst, crs_dep, crs_arr, dep=None, arr=None, dep_delay=None, arr_delay=None,
        woff=None, won=None, taxi_out=None, taxi_in=None, canc=0, div=0, carrier="B6"):
    return {"FlightDate": date, "Reporting_Airline": carrier, "Tail_Number": tail,
            "Flight_Number_Reporting_Airline": fl, "Origin": org, "Dest": dst,
            "CRSDepTime": crs_dep, "DepTime": dep, "DepDelay": dep_delay, "TaxiOut": taxi_out,
            "WheelsOff": woff, "WheelsOn": won, "TaxiIn": taxi_in, "CRSArrTime": crs_arr,
            "ArrTime": arr, "ArrDelay": arr_delay, "Cancelled": canc, "Diverted": div}


def synthetic_fixture():
    """SYNTHETIC legs. Returns (BOS legs, other legs of those tails, expected outcome by inbound flight)."""
    L, O, exp = [], [], {}
    # N1 overnight: ORD->BOS sched 23:30, actual 00:15 next day; BOS->LAX next day 01:00 sched, 01:05 actual
    L.append(leg("N1", "2026-04-01", 101, "ORD", "BOS", 2000, 2330, 2045, 15, 45, 45, 2058, 8, 13, 7))
    L.append(leg("N1", "2026-04-02", 102, "BOS", "LAX", 100, 400, 105, 420, 5, 20, 120, 400, 15, 10))
    exp[101] = "matched"
    # N2 intervening flight elsewhere: DCA->BOS, then JFK->ORD (BOS->JFK unreported), then BOS->MIA
    L.append(leg("N2", "2026-04-01", 201, "DCA", "BOS", 830, 1000, 830, 1000, 0, 0, 840, 955, 10, 5))
    O.append(leg("N2", "2026-04-01", 202, "JFK", "ORD", 1300, 1430, 1300, 1430, 0, 0))
    L.append(leg("N2", "2026-04-01", 203, "BOS", "MIA", 1500, 1830, 1500, 1830, 0, 0, 1515, 1820, 15, 10))
    exp[201] = "intervening_flight_elsewhere"
    # N3 cancelled inbound, N4 diverted inbound
    L.append(leg("N3", "2026-04-01", 301, "PHL", "BOS", 900, 1030, canc=1))
    L.append(leg("N3", "2026-04-01", 302, "BOS", "PHL", 1130, 1300, 1130, 1300, 0, 0))
    exp[301] = "inbound_cancelled"
    L.append(leg("N4", "2026-04-01", 401, "PHL", "BOS", 900, 1030, 900, None, 0, None, div=1))
    exp[401] = "inbound_diverted"
    # N5 outbound cancelled
    L.append(leg("N5", "2026-04-01", 501, "BWI", "BOS", 700, 830, 700, 830, 0, 0, 710, 825, 10, 5))
    L.append(leg("N5", "2026-04-01", 502, "BOS", "BWI", 930, 1100, canc=1))
    exp[501] = "outbound_cancelled"
    # N6 two arrivals in a row: first -> next_leg_is_another_bos_arrival, second matched
    L.append(leg("N6", "2026-04-01", 601, "CLT", "BOS", 600, 830, 600, 830, 0, 0, 610, 825, 10, 5))
    L.append(leg("N6", "2026-04-01", 602, "EWR", "BOS", 1200, 1300, 1200, 1310, 0, 10, 1215, 1305, 15, 5))
    L.append(leg("N6", "2026-04-01", 603, "BOS", "EWR", 1400, 1500, 1420, 1520, 20, 20, 1440, 1515, 20, 5))
    exp[601], exp[602] = "next_leg_is_another_bos_arrival", "matched"
    # N7 long stay (10 h), N8 no next leg, missing tail
    L.append(leg("N7", "2026-04-01", 701, "ATL", "BOS", 500, 800, 500, 800, 0, 0, 510, 755, 10, 5))
    L.append(leg("N7", "2026-04-01", 702, "BOS", "ATL", 1800, 2100, 1800, 2100, 0, 0, 1810, 2055, 10, 5))
    exp[701] = "long_stay"
    L.append(leg("N8", "2026-04-01", 801, "SFO", "BOS", 700, 1530, 700, 1530, 0, 0, 720, 1525, 20, 5))
    exp[801] = "no_next_leg"
    L.append(leg(None, "2026-04-01", 901, "MCO", "BOS", 700, 1000, 700, 1000, 0, 0))
    exp[901] = "missing_tail"
    return pd.DataFrame(L), pd.DataFrame(O), exp


class TestRotations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bos, other, cls.exp = synthetic_fixture()
        cls.legs = R.prepare_legs(bos)
        cls.rot, cls.counts, cls.outcome = R.match_rotations(cls.legs, other)
        fl = cls.legs.Flight_Number_Reporting_Airline
        cls.by_flight = {int(fl[i]): o for i, o in cls.outcome.items()}

    def test_expected_outcomes(self):
        self.assertEqual(self.by_flight, self.exp)

    def test_overnight_pairing(self):
        r = self.rot[self.rot.in_flight == "B6101"].iloc[0]
        self.assertEqual(r.out_flight, "B6102")
        self.assertEqual(str(r.in_act_arr_local), "2026-04-02 00:15:00")
        self.assertAlmostEqual(r.gate_ground_min, 50.0)            # 00:15 -> 01:05
        self.assertAlmostEqual(r.landing_to_takeoff_min, 72.0)     # 00:08 -> 01:20
        self.assertAlmostEqual(r.sched_ground_min, 90.0)           # 23:30 -> 01:00 next day
        self.assertAlmostEqual(r.inbound_arr_delay_min, 45.0)

    def test_intervening_needs_national_sequence(self):
        bos, _, _ = synthetic_fixture()
        rot, _, outcome = R.match_rotations(R.prepare_legs(bos), None)
        self.assertIn("B6201", set(rot.in_flight))                 # undetectable from BOS legs alone

    def test_cancelled_diverted_excluded(self):
        for f in ("B6301", "B6401", "B6501"):
            self.assertNotIn(f, set(self.rot.in_flight))
        self.assertEqual(self.counts["inbound_cancelled"], 1)
        self.assertEqual(self.counts["inbound_diverted"], 1)
        self.assertEqual(self.counts["outbound_cancelled"], 1)

    def test_counts_add_up(self):
        n_in = int((self.legs.direction == "in").sum())
        self.assertEqual(len(self.rot) + sum(self.counts.values()), n_in)
        self.assertEqual(len(self.rot), (self.outcome == "matched").sum())
        self.assertEqual(self.counts["long_stay"], 1)

    def test_recent_arrivals_past_only(self):
        r = self.rot.set_index("in_flight")
        # no BOS actual gate arrival in [12:10, 13:10) in the fixture
        self.assertEqual(r.loc["B6602", "recent_arrivals"], 0)
        t = pd.Series(pd.to_datetime(["2026-04-01 10:30"]).tz_localize("UTC"))
        ref = pd.Series(pd.to_datetime(["2026-04-01 09:40", "2026-04-01 10:00", "2026-04-01 10:30",
                                        "2026-04-01 10:45"]).tz_localize("UTC"))
        self.assertEqual(R.recent_arrival_counts(t, ref)[0], 2)   # 09:40 and 10:00; not 10:30 itself


def synthetic_rotations(n_per_month=150, months=("2026-01", "2026-02", "2026-03", "2026-04"), seed=1):
    """SYNTHETIC rotation table for split / leakage / model-plumbing tests (not real data)."""
    rng = np.random.default_rng(seed)
    rows = []
    for mo in months:
        for _ in range(n_per_month):
            buf = rng.uniform(40, 120)
            ind = rng.exponential(15) - 8
            ground = max(buf - ind, 35) + rng.normal(0, 8)
            rows.append({"carrier": rng.choice(["B6", "DL", "AA"]), "sched_dep_hour": int(rng.integers(6, 23)),
                         "dow": int(rng.integers(0, 7)), "inbound_arr_delay_min": ind, "sched_ground_min": buf,
                         "recent_arrivals": float(rng.integers(0, 40)), "gate_ground_min": ground,
                         "out_dep_delay_min": ind + ground - buf, "month": mo, "DepDelay": ind + ground - buf})
    return pd.DataFrame(rows)


class TestModel(unittest.TestCase):
    def test_chronological_split(self):
        rot = synthetic_rotations().sample(frac=1, random_state=0)
        tr, va, te, info = M.chronological_split(rot)
        self.assertEqual(info, {"train": ["2026-01", "2026-02"], "validation": ["2026-03"], "test": ["2026-04"]})
        self.assertLess(tr.month.max(), va.month.min())
        self.assertLess(va.month.max(), te.month.min())

    def test_no_future_leakage(self):
        rot = synthetic_rotations()
        fb = M.FeatureBuilder().fit(rot[rot.month < "2026-03"])
        self.assertFalse(set(fb.feature_names) & M.FORBIDDEN)
        for f in ("out_dep_delay_min", "DepDelay", "gate_ground_min", "taxi_out_min", "WheelsOff", "DepTime"):
            self.assertIn(f, M.FORBIDDEN)
        x1 = fb.matrix(rot)
        scrambled = rot.assign(out_dep_delay_min=0.0, DepDelay=999.0, gate_ground_min=-1.0)
        np.testing.assert_array_equal(x1, fb.matrix(scrambled))
        # carrier stats come from training months only
        self.assertAlmostEqual(fb.glob["med_ground"], rot[rot.month < "2026-03"].gate_ground_min.median())

    def test_train_save_predict(self):
        res = M.train_and_evaluate(synthetic_rotations(), log=lambda *a: None)
        best = res.pop("_best")
        for t in M.TARGETS:
            self.assertIn("baseline_carrier_median", res["targets"][t]["models"])
        cal = res["targets"]["dep_d15"]["models"]["logistic"]["test"]["calibration_table"]
        self.assertEqual(len(cal), 10)
        self.assertEqual(sum(r["n"] for r in cal), res["n"]["test"])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "models.pkl")
            self.assertIsNone(M.predict_for_arrival("B6", 10, 2, 20, 60, 12, path=p))
            M.save_models(best, {}, p)
            out = M.predict_for_arrival("B6", 10, 2, 20, 60, 12, path=p)
            self.assertEqual(set(out["models"]), set(M.TARGETS))
            self.assertTrue(0 <= out["p_dep_delay_15"] <= 1)
            self.assertTrue(np.isfinite(out["gate_ground_min"]))
            self.assertIsNotNone(M.predict_for_arrival("ZZ", 3, 6, -10, 45, 0, path=p))   # unseen carrier


if __name__ == "__main__":
    unittest.main()
