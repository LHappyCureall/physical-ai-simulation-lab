"""CPU checks of the pepper mesh and reduced-order plant, without Isaac Sim."""

import unittest

import numpy as np

from asset_lab.pepper import Bending, Foliage, SOIL, validate


class PepperTests(unittest.TestCase):
    def test_geometry_and_fixed_root(self):
        foliage = Foliage()
        for name, p, faces, stem, leaf in foliage.surfaces():
            with self.subTest(layer=name):
                self.assertTrue(np.isfinite([p, stem, leaf]).all())
                self.assertGreaterEqual(int(faces.min()), 0)
                self.assertLess(int(faces.max()), len(p))
                a, b, c = p[faces].transpose(1, 0, 2)
                area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
                self.assertGreater(area.min(), 0)
                np.testing.assert_array_equal(stem[p[:, 2] <= SOIL], 0.)
                np.testing.assert_array_equal(leaf[p[:, 2] <= SOIL], 0.)

    def test_constant_velocity_and_step_response(self):
        plant = Bending()
        for _ in range(60):
            plant.step(0., 1/120)
        np.testing.assert_array_equal(plant.q, [0., 0.])
        plant.step(1., 1/120)
        self.assertLess(plant.q[0], 0.)
        self.assertLess(plant.q[1], 0.)
        for _ in range(600):
            plant.step(1., 1/120)
        np.testing.assert_allclose(plant.q, [0., 0.], atol=1e-5)

    def test_reverse_pulse_and_invalid_recordings(self):
        # Prescribed base-velocity trace to check the coupling and audit in isolation.
        plant = Bending()
        rows = []
        x = 0.
        for i in range(481):
            vx = max(0., 1-(i-42)/30) if i >= 42 else 0.
            if i >= 228:
                vx -= max(0., 1-(i-228)/30)
            x += vx/120
            plant.step(vx, 1/120)
            if i % 4 == 0:
                rows.append([x, 0., vx, *plant.q])
        names = ("pot_x_m", "pot_z_m", "pot_vx_mps", "stem_m", "leaf_m")
        arrays = dict(zip(names, np.asarray(rows).T))
        self.assertGreater(validate(arrays)["travel_mm"], 100.)
        for name in ("stem_m", "pot_vx_mps", "leaf_m"):
            with self.subTest(channel=name), self.assertRaises(ValueError):
                validate({**arrays, name: np.zeros(len(rows))})
