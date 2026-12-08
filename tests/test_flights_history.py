"""OpenSky flight-list importer: download handling with a fake API, conversion, coverage gaps, and
the full analysis on SYNTHETIC flight files written to a temporary directory (never data/flights)."""
import json
import os
import re
import tempfile
import unittest
from datetime import date

from aeroflow.live import flights_history as F
from aeroflow.live import history as H
from aeroflow.live.config import LiveConfig

D1, D2 = date(2026, 11, 2), date(2026, 11, 3)


def rec(kind, d, flights, status=200, error=None, synthetic=True):
    b, e = F.utc_day(d)
    return {"endpoint": f"flights/{kind}", "airport": "KBOS", "begin": b, "end": e, "fetched_utc": e + 3600,
            "status": status, "error": error, "flights": flights, "synthetic": synthetic}


def fl(icao, first, last, cs):
    return {"icao24": icao, "firstSeen": first, "lastSeen": last, "callsign": cs + "  ",
            "estDepartureAirport": None, "estArrivalAirport": None}


def synthetic_days(days, per_day=120, seed=0):
    """SYNTHETIC arrival/departure lists: each aircraft lands, sits 25-150 min, departs."""
    import random
    r = random.Random(seed)
    out = []
    for d in days:
        b, _ = F.utc_day(d)
        arr, dep = [], []
        for i in range(per_day):
            icao = f"{r.randrange(16**6):06x}"
            land = b + r.randrange(0, 20 * 3600)
            off = land + 60 * r.randrange(25, 150)
            cs = f"DEMO{r.randrange(1000):03d}"
            arr.append(fl(icao, land - 5400, land, cs))
            dep.append(fl(icao, off, off + 4000, cs))
        out += [rec("arrival", d, arr), rec("departure", d, dep)]
    return out


def write(dirname, recs):
    os.makedirs(dirname, exist_ok=True)
    for r in recs:
        kind = r["endpoint"].split("/")[-1]
        name = f"synthetic_kbos_{kind}_{r['begin']}.json"
        with open(os.path.join(dirname, name), "w", encoding="utf-8") as f:
            json.dump(r, f)


class TestConversion(unittest.TestCase):
    def test_events_use_last_seen_for_arrivals_and_first_seen_for_departures(self):
        rs = [rec("arrival", D1, [fl("ABC123", 100, 5000, "JBU1"), fl("abc123", 100, 5000, "JBU1")]),
              rec("departure", D1, [fl("abc123", 8000, 9000, "JBU2")]),
              rec("departure", D1, [fl("fff000", 1, 2, "X")], status=None, error="HTTP 500")]
        ev = F.events_from_records(rs)
        self.assertEqual([(e["kind"], e["icao24"], e["t_utc"], e["callsign"]) for e in ev],
                         [("landing", "abc123", 5000.0, "JBU1"), ("departure", "abc123", 8000.0, "JBU2")])
        pairs, excl = H.pair_turnarounds(ev)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["real_ground_min"], 50.0)

    def test_missing_departure_day_is_a_gap_not_filled(self):
        rs = [rec("arrival", D1, []), rec("departure", D1, []), rec("arrival", D2, []),
              rec("departure", D2, [], status=None, error="HTTP 503")]
        window, gaps, stats = F.coverage(rs)
        self.assertEqual(window, (float(F.utc_day(D1)[0]), float(F.utc_day(D2)[1])))
        self.assertEqual(len(gaps), 1)
        self.assertAlmostEqual(gaps[0]["minutes"], 24 * 60, delta=1)
        self.assertEqual(stats["departure"]["windows_failed"], 1)

    def test_404_counts_as_an_empty_successful_day(self):
        self.assertTrue(F.is_ok(rec("arrival", D1, [], status=404)))
        self.assertFalse(F.is_ok(rec("arrival", D1, [], status=500, error="HTTP 500")))


class TestFetch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = LiveConfig()          # no credentials: no token request is made
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def fake(self, answers):
        def get(url, headers):
            self.calls.append(url)
            a = answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return a
        return get

    def test_saves_raw_responses_skips_today_and_keeps_good_files(self):
        get = self.fake([(200, [fl("a", 1, 2, "JBU1")]), (404, None), (500, None), (200, [])])
        r = F.fetch_range(D1, date(2026, 11, 4), self.cfg, self.tmp.name, today=date(2026, 11, 4),
                          pause_s=0, get=get, log=lambda *_: None)
        self.assertEqual(len(r["saved"]), 3)
        self.assertEqual(len(r["failed"]), 1)
        self.assertEqual(r["skipped_not_available"], ["2026-11-04"])
        self.assertTrue(all("airport=KBOS" in u and "begin=" in u and "end=" in u for u in self.calls))
        with open(F.file_for(self.tmp.name, "arrival", D1)) as fh:
            saved = json.load(fh)
        self.assertEqual(saved["flights"], [fl("a", 1, 2, "JBU1")])
        self.assertEqual(saved["end"] - saved["begin"], 86399)
        # second run: only the failed file is retried
        self.calls.clear()
        r2 = F.fetch_range(D1, D2, self.cfg, self.tmp.name, today=date(2026, 11, 4), pause_s=0,
                           get=self.fake([(200, [])]), log=lambda *_: None)
        self.assertEqual(len(self.calls), 1)
        self.assertIn("flights/arrival", self.calls[0])
        self.assertEqual(len(r2["kept"]), 3)

    def test_rate_limit_stops_the_download(self):
        r = F.fetch_range(D1, D2, self.cfg, self.tmp.name, today=date(2026, 12, 1), pause_s=0,
                          get=self.fake([(200, []), F.RateLimited("120")]), log=lambda *_: None)
        self.assertIn("429", r["rate_limited"])
        self.assertEqual(len(r["saved"]), 1)
        self.assertEqual(len(self.calls), 2)

    def test_auth_error_is_reported(self):
        out = F.fetch_window("arrival", 0, 10, self.cfg, get=lambda u, h: (403, None))
        self.assertIn("OPENSKY_CLIENT_ID", out["error"])
        self.assertIn("anonymous", out["error"])
        self.assertFalse(F.is_ok(out))


class TestFlightsPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = os.path.join(cls.tmp.name, "flights")
        recs = synthetic_days([D1, D2])
        recs[-1] = rec("departure", D2, [], status=None, error="HTTP 503")   # day-2 departures failed
        write(d, recs)
        cls.res = F.analyse(d, os.path.join(cls.tmp.name, "reports", "flights_history_report.html"),
                            estimator=H.train_estimator(), cfg=LiveConfig())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_counts_and_labels(self):
        s = self.res["summary"]
        self.assertGreater(s["pairs"], 50)
        self.assertEqual(s["events"]["landings"], s["pairs"] + sum(s["exclusions"].values()))
        self.assertEqual(s["data_label"], "SYNTHETIC")
        self.assertTrue(s["headline"].startswith("SYNTHETIC TEST DATA"))
        self.assertIn("synthetic test files", s["headline"])
        self.assertEqual(s["source"]["kind"], "opensky_flights")
        self.assertEqual(len(s["gaps"]), 1)                      # the failed departure day
        self.assertGreater(s["exclusions"]["no_departure_seen"], 0)

    def test_outputs_do_not_overwrite_the_recordings_report(self):
        p = self.res["paths"]
        self.assertTrue(p["json"].endswith("flights_history_results.json"))
        self.assertTrue(p["csv"].endswith("flights_history_flights.csv"))
        with open(p["html"], encoding="utf-8") as fh:
            html = fh.read()
        self.assertIsNone(re.search(r"https?://", html))
        self.assertNotRegex(html, r"<script[^>]+src=")
        self.assertIn("OpenSky flight lists", html)

    def test_no_flight_departs_before_its_std(self):
        for by_pier in self.res["sims"].values():
            for sim in by_pier.values():
                for a in sim.ac.values():
                    self.assertGreaterEqual(a.off_block, a.spec.sched_out - 1e-9)


if __name__ == "__main__":
    unittest.main()
