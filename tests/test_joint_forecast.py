"""Development data only. No test outcomes are needed to freeze this pipeline."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

from joint_lab.bank import candidates, hypotheses, D
from joint_lab.data import load, sensor
from joint_lab.score import choose, stats, report, METHODS

ROOT = Path(__file__).resolve().parents[1]/"reference"/"joint"


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, a = load(ROOT/"training", "val")
        cls.raw = x
        cls.p = sensor(x, "val")[:4]
        cls.a = a[:4]

    def test_context_independent_of_branch(self):
        features, paths = candidates(self.p, self.a)
        other, rev = candidates(self.p, self.a[:, ::-1])
        np.testing.assert_array_equal(features, other)
        np.testing.assert_allclose(paths, rev[:, :, ::-1], atol=1e-7)
        self.assertEqual(paths.shape, (4, D, 4, 40, 2, 2))

    def test_illegal_context(self):
        with self.assertRaises(ValueError):
            hypotheses(np.full_like(self.p, np.nan))
        with self.assertRaises(ValueError):
            hypotheses(self.p[:, :-1])
        with self.assertRaises(ValueError):
            candidates(self.p, self.a*0.)

    def test_terminal_choices(self):
        truth = np.zeros((3,8,40,2,2))
        truth[:, :, -1, :, 0] = np.arange(8)[None, :, None]*.01
        goal = truth[:, 5, -1]
        np.testing.assert_array_equal(choose(truth, goal), [5]*3)
        pred = np.roll(truth, -1, axis=1)
        rec = stats(pred, truth, goal)[0]
        self.assertAlmostEqual(rec["regret_mm"], 10.)
        self.assertEqual(rec["exact_choice"], 0)
        specs = [dict(group=0, kind="slide")]*3
        summary = report("fixture", specs, truth, goal, {m: truth for m in METHODS})
        self.assertAlmostEqual(summary["oracle_mm"], 0.)
        self.assertAlmostEqual(summary["methods"]["learned"]["ade_mm"], 0.)
        with self.assertRaises(ValueError):
            stats(truth[:, :-1], truth, goal)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch")
    def test_no_lookahead(self):
        from joint_lab.forecast import forecast
        a2 = self.a.copy()
        a2[:, :, 20:] = -self.a[:, :, 20:]
        original, w = forecast(ROOT/"models", self.p, self.a)
        changed, v = forecast(ROOT/"models", self.p, a2)
        np.testing.assert_array_equal(w, v)
        np.testing.assert_allclose(w.sum(1), 1, atol=1e-6)
        for key in METHODS:
            np.testing.assert_allclose(original[key][:,:,:16], changed[key][:,:,:16], atol=1e-6)
            self.assertGreater(np.max(abs(original[key]-changed[key])), .01)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch")
    def test_checkpoints(self):
        import json
        from joint_lab.forecast import forecast
        from joint_lab.data import digest
        x, a = load(ROOT/"training", "val")
        pred, _ = forecast(ROOT/"models", sensor(x, "val"), a)
        for key, name in (("learned","evidence"),("gru","gru")):
            log = json.loads((ROOT/"models"/(name+".json")).read_text())
            config = log["config"]
            self.assertEqual(config["dataset"], digest(ROOT/"training"/"manifest.json"))
            best = min(log["history"], key=lambda r:r["val_mm"])
            self.assertEqual(config["selected_step"], best["step"])
            ade = np.linalg.norm(pred[key]-x[:,:,5:], axis=-1).mean()*1000
            self.assertAlmostEqual(float(ade), best["val_mm"], delta=.002)
