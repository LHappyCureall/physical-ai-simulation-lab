"""CPU checks for the cloth dynamics used in the Isaac Sim scene."""
import unittest

import numpy as np

from asset_lab.canopy import Canopy, DT, RADIUS, probe, validate


class TestCanopy(unittest.TestCase):
    def test_pinned_ends_and_sphere_projection(self):
        cloth = Canopy()
        pins = cloth.p[[0, -1]].copy()
        # Start the rising probe in the cloth to force a projection.
        self.assertLess(np.linalg.norm(cloth.p-probe(1.), axis=-1).min(), RADIUS)
        cloth.step(1., DT)
        distances = np.linalg.norm(cloth.p-cloth.center, axis=-1)
        self.assertGreaterEqual(distances.min(), RADIUS - 1.e-10)
        np.testing.assert_array_equal(cloth.p[[0, -1]], pins)

    def test_no_contact_cannot_pass_as_lift(self):
        signals = dict(gap_mm=np.full(121, 200.), lift_mm=np.full(121, 330.),
                       rms_mm=np.linspace(100., 0., 121), max_strain=np.zeros(121))
        with self.assertRaises(ValueError):
            validate(signals)
