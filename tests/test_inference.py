"""Check label-free inference against the independently scored experiment."""
import json
from pathlib import Path
import unittest

import numpy as np

from probe_push.predict import recommend

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "reference"


class GuardTests(unittest.TestCase):
    def test_reference_decisions_match_batch_and_need_no_labels(self):
        with np.load(MODELS / "second_physx.npz") as r:
            for routed in (False, True):
                idx = np.flatnonzero(r["flag"] == routed)[0]
                action = recommend(MODELS, r["probe"][idx]*1000, 350)
                self.assertEqual(action["method"], "fit" if routed else "mlp")
                self.assertAlmostEqual(action["simulated_pulse_N"], r["force"][idx*12+6], places=8)

    def test_example(self):
        samples = json.loads((ROOT / "examples" / "light_001_mm.json").read_text())
        answer = recommend(MODELS, samples, 350)
        self.assertEqual(answer["method"], "fit")
        self.assertAlmostEqual(answer["simulated_pulse_N"], 2.25405947, places=6)
        for invalid in (samples[:-1], [np.nan]*18, [float("inf")]*18):
            with self.assertRaises(ValueError):
                recommend(MODELS, invalid, 350)
