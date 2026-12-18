"""Pose-only acceptance and failure cases for guided contact tasks."""
import unittest

import numpy as np

from scene_lab.implements import FRONT, GOAL, HALF, START, _stroke, score


TIMES = np.arange(361) / 120
BIN = (.35, .24, .16)
TOOL = (.42, .18, .072)


def poses():
    data = np.zeros((len(TIMES), 7))
    data[:, -1] = 1.
    return data


class TestImplements(unittest.TestCase):
    def test_ball_requires_entry_and_retention(self):
        p = poses()
        descent = BIN[2]+.225-4.905*TIMES**2
        p[:, 2] = np.maximum(descent, BIN[2]+.028)
        self.assertEqual(score("container", BIN, p)["stages"], 1)
        p[:, 2] = np.maximum(descent, .041)
        self.assertTrue(score("container", BIN, p)["passed"])
        p[-50:, 0] = BIN[0]
        self.assertEqual(score("container", BIN, p)["stages"], 2)
        p[:] = p[120]
        self.assertEqual(score("container", BIN, p)["stages"], 0)

    def test_sweep_requires_delivery_and_release(self):
        p = poses()
        p[:, :3] = (START, -.26*TOOL[1], HALF)
        self.assertEqual(score("tool", TOOL, p)["stages"], 0)
        face = FRONT+np.array([_stroke(t) for t in TIMES])
        self.assertAlmostEqual(face.max()+HALF, GOAL)
        self.assertGreater(face.max()-face[-1], .12)
        p[:, 0] = np.maximum(START, face+HALF)
        self.assertEqual(score("tool", TOOL, p)["stages"], 2)
        p[:, 0] = np.maximum.accumulate(p[:, 0])
        self.assertTrue(score("tool", TOOL, p)["passed"])
        p[-1, 0] += .008
        self.assertEqual(score("tool", TOOL, p)["stages"], 2)
        p[:, 0] = np.minimum(p[:, 0], GOAL-.025)
        self.assertEqual(score("tool", TOOL, p)["stages"], 1)

    def test_invalid_pose_rejected(self):
        for value in (0., np.nan):
            p = poses()
            p[150, -1] = value
            with self.assertRaises(ValueError):
                score("container", BIN, p)
