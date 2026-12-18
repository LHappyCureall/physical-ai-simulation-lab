"""V11 split, parameter recovery, ablation isolation and audit checks."""
import unittest
from pathlib import Path
import numpy as np

from scene_lab.motion_protocol import cases, force, rotation, label, markers, MASS
from scene_lab.motion_predict import forward, estimate
from scene_lab.motion_score import check_track, compare, verify


class MotionPipelineTests(unittest.TestCase):
    def test_visible_twins(self):
        dev = cases("dev")
        self.assertEqual(len(dev), 6)
        for g in range(2):
            trio = [row for row in dev if row["group"] == g]
            self.assertEqual({label(r) for r in trio}, {"left", "right", "slide"})
            for key in ("yaw", "width", "center"):
                self.assertTrue(all(r[key] == trio[0][key] for r in trio))

    def test_known_force(self):
        np.testing.assert_allclose(force(0, True), [0., -3.6, 0.])
        np.testing.assert_allclose(np.sum([force(i, False) for i in range(72)], axis=0), 0.)
        self.assertEqual(force(60, False), (0., 0., 0.))

    def test_inverse_and_prefix_separation(self):
        for row in cases("dev"):
            zero = np.array([[-.35*row["width"], -.012], [.35*row["width"], -.012]])
            rest = zero @ rotation(row["yaw"]).T + row["center"]
            obs = forward(row, rest, row["mass"])
            full = estimate(obs)
            self.assertAlmostEqual(full["identified"]["model"]["mass"], row["mass"], places=4)
            self.assertEqual(label(full["active"]["model"]), label(row))
            obs[3:] = np.nan
            partial = estimate(obs)
            self.assertEqual(partial["short"], full["short"])
            self.assertEqual(partial["static"], full["static"])

    def test_missing_is_not_filtered(self):
        results = estimate(np.full((5, 2, 2), np.nan))
        self.assertTrue(results["active"]["fallback"])
        self.assertEqual(results["identified"]["model"]["mass"], MASS)
        self.assertEqual(results["active"]["model"], results["static"]["model"])

    def test_reject_invalid_traces(self):
        row = cases("dev")[0]
        q = np.array([[*row["center"], .24, 0., 0., 0., 1.]]*5)
        xy = markers(q, row["width"])
        with self.assertRaises(ValueError):
            check_track(q, xy, row)
        with self.assertRaises(ValueError):
            compare({"value": .07}, {"value": .09})

    def test_dev_roundtrip(self):
        report = verify(Path(__file__).resolve().parents[1]/"reference/motion/dev", "dev")
        self.assertEqual(len(report["rows"]), 6)
        self.assertEqual(report["total"], 60)
