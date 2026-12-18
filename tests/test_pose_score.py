"""Geometry bounds and incident timing are independent of the forecasting network."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import FLOOR, CELL, CELLS, HEIGHT
from pose_lab.score import project, window


class PoseScore(unittest.TestCase):
    def test_project(self):
        rng = np.random.default_rng(351)
        p = rng.normal(size=(6, 5, 3, 7))
        q = project(p)
        np.testing.assert_array_equal(p[..., 3:], q[..., 3:])
        np.testing.assert_allclose(project(q), q, atol=1e-10)
        corners = (np.indices((2, 2, 2)).reshape(3, -1).T-.5)*[CELL, CELL, HEIGHT]
        for scene in q.reshape(-1, 3, 7):
            for pose, cells in zip(scene, CELLS):
                offsets = np.column_stack((cells, np.zeros(len(cells))))
                points = (offsets[:, None]+corners).reshape(-1, 3)
                world = Rotation.from_quat(pose[3:]).apply(points)+pose[:3]
                self.assertTrue((world[:, 2] >= FLOOR-1.e-10).all())
                self.assertTrue((abs(world[:, :2]) <= .38+1.e-10).all())

    def test_hits(self):
        pair = np.zeros((4, 240, 3, 3))
        pair[0, [0, 1, 13], 0, 1] = .002
        pair[1, [11, 24], 1, 2] = .002
        pair[2, [10, 132], 0, 2] = .002
        pair[3, 0, 0, 1] = .001
        # Eleven quiet ticks are insufficient. A late second hit lacks a full window.
        np.testing.assert_array_equal(window(pair), [[0, 1, 2], [0, 0, 0]])
        np.testing.assert_array_equal(window(pair, second=True), [[1], [2]])
