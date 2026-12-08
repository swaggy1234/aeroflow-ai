"""Monte Carlo page: the JavaScript engine (run with Node), the observed-data digest, and the page itself."""
import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest

from aeroflow.live.observed import observed_digest

HERE = os.path.dirname(__file__)
STATIC = os.path.join(HERE, "..", "aeroflow", "live", "static")


def find_node():
    n = shutil.which("node")
    if n:
        return n
    c = sorted(glob.glob(os.path.expanduser("~/.nvm/versions/node/*/bin/node")))
    return c[-1] if c else None


class TestEngine(unittest.TestCase):
    def test_engine_checks_pass_in_node(self):
        node = find_node()
        if not node:
            self.skipTest("Node.js not installed")
        p = subprocess.run([node, os.path.join(HERE, "js", "test_mc_engine.js")], capture_output=True, text=True,
                           timeout=600)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("FAIL", p.stdout)


class TestObservedDigest(unittest.TestCase):
    def test_repeats_the_report_and_skips_missing_ones(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(observed_digest(d), {"sources": []})
            summary = {"data_label": "RECORDED (OpenSky)", "synthetic_frames": 0, "pairs": 2,
                       "real_ground_min": {"median": 61.0, "p10": 50.0, "p90": 72.0},
                       "assumptions": {"taxi_in_min": 6.0, "taxi_out_min": 15.0, "min_turn_min": 20, "max_turn_min": 180},
                       "events": {"landings": 5, "departures": 4}, "window_hours": 3.0}
            with open(os.path.join(d, "history_results.json"), "w") as f:
                json.dump({"summary": summary, "flights": [{"real_ground_min": 50.0}, {"real_ground_min": 72.0}]}, f)
            with open(os.path.join(d, "flights_history_results.json"), "w") as f:
                f.write("{not json")
            out = observed_digest(d)["sources"]
            self.assertEqual(len(out), 2)
            self.assertEqual(out[0]["ground_min"], [50.0, 72.0])
            self.assertEqual(out[0]["taxi_out_min"], 15.0)
            self.assertFalse(out[0]["synthetic"])
            self.assertIn("unreadable", out[1]["error"])

    def test_synthetic_report_is_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "history_results.json"), "w") as f:
                json.dump({"summary": {"synthetic_frames": 10, "data_label": "SYNTHETIC"}, "flights": []}, f)
            self.assertTrue(observed_digest(d)["sources"][0]["synthetic"])


class TestPage(unittest.TestCase):
    def test_page_is_local_only_and_labels_each_technique(self):
        with open(os.path.join(STATIC, "montecarlo.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertIsNone(re.search(r"https?://(?!127\.0\.0\.1)", html), "no external URLs")
        self.assertIn('<script src="mc_engine.js">', html)
        for label in ("PROBABILITY", "OPTIMIZATION", "MACHINE LEARNING", "OBSERVED", "SIMULATED", "ASSUMPTION"):
            self.assertIn(label, html)
        self.assertIn('value="10000" selected', html)
        self.assertIn('role="img"', html)


if __name__ == "__main__":
    unittest.main()
