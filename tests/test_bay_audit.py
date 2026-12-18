"""The benchmark-inspired control should fail if the box only looks hollow."""
from pathlib import Path
import unittest

import numpy as np

from asset_lab.bay_audit import appearance, frame, physical

ROOT = Path(__file__).resolve().parents[1]/"reference"/"bay"


class WorkshopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT/"physics.npz") as data:
            cls.pose = data["pose"].astype(float)

    def test_visibility_does_not_determine_containment(self):
        a, b = [frame(ROOT/f"hold_{name}.npz") for name in ("recovered", "filled")]
        self.assertGreater(appearance(a, b)["foreground_iou"], .999)
        for index, stages in [(1, 2), (2, 0)]:
            score = physical(self.pose[:, index], .35, .64, .41)
            self.assertEqual(score["completed_stages"], stages)

    def test_failure_after_load_preserves_one_stage(self):
        p = self.pose[:, 1].copy()
        p[145:, 3, 0] += .6
        score = physical(p, .35, .64, .41)
        self.assertEqual(score["completed_stages"], 1)

    def test_missing_impulse_and_bad_quaternion(self):
        p = self.pose[:, 1].copy()
        p[:, 0, 0] = p[0, 0, 0]
        with self.assertRaisesRegex(ValueError, "response"):
            physical(p, .35, .64, .41)
        p[120, 0, 3:] = 0
        with self.assertRaises(AssertionError):
            physical(p, .35, .64, .41)
