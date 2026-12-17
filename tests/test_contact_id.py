"""Closed-form impulse response tests. No simulator or robot assets required."""
import json
import unittest

import numpy as np

from probe_push.contact_id import estimate


def pulse(mass=.26, mu=.22, force=5., length=12, delay=36, hz=240):
    """Exact position for a constant force pulse and subsequent Coulomb slide."""
    impulses = np.zeros(2*hz)
    impulses[delay:delay+length] = force / hz
    step = np.arange(2*hz + 1)
    active = np.clip(step-delay, 0, int(np.floor(force*length / (mass*mu*9.81))))
    driven = np.minimum(active, length)
    travel = (force/mass * driven * (2*active-driven+1)
              - mu*9.81 * active*(active+1)) / (2*hz**2)
    return step / hz, travel, impulses


class ContactIDTests(unittest.TestCase):
    def test_inverse_and_contact_timing(self):
        for mass, mu, force, length in [(.26, .22, 5., 12), (.38, .36, 4., 34),
                                        (.16, .11, 42., 1), (.34, .18, 2., 58)]:
            for stride in (2, 4, 8):
                with self.subTest(mass=mass, stride=stride):
                    t, dx, j = pulse(mass, mu, force, length)
                    r = estimate(t[::stride], .381 + dx[::stride], j)
                    json.dumps(r, allow_nan=False)
                    np.testing.assert_allclose([r["mass_kg"], r["mu"], r["offset_m"]],
                                               [mass, mu, .381], atol=1e-7)
                    self.assertAlmostEqual(r["impulse_Ns"], force*length/240)
                    self.assertEqual(r["contact_steps"], length)
                    self.assertLess(r["rmse_mm"], 1e-4)
                    self.assertFalse(r["at_bound"])

    def test_occlusion_outlier_and_noise(self):
        t, dx, j = pulse()
        rng = np.random.default_rng(324)
        x = .379 + dx[::4] + rng.normal(0, .0004, len(t[::4]))
        x[9:14] = np.nan  # hand obscures the first contact
        x[21] -= .012
        r = estimate(t[::4], x, j)
        self.assertEqual(r["visible_frames"], len(x)-5)
        np.testing.assert_allclose([r["mass_kg"], r["mu"]], [.26, .22], rtol=.02)
        self.assertLess(r["rmse_mm"], 2.)

    def test_second_impact_after_a_stop(self):
        t, dx, j = pulse(.28, .32, 3.5, 9, 42)
        _, dx2, j2 = pulse(.28, .32, 5., 10, 210)
        r = estimate(t[::4], (-.1 + dx + dx2)[::4], j + j2)
        np.testing.assert_allclose([r["mass_kg"], r["mu"]], [.28, .32], atol=1e-7)

    def test_ambiguity_and_malformed_data(self):
        t, x, j = pulse()
        endpoints = x.copy()
        endpoints[36:240] = np.nan
        for tt, xx, jj in [(t, endpoints, j), (t, x, j*0), (t, x, -j),
                            (t, x*0, j), (t+.001, x, j), (t, x, j[:-1]),
                            (t, x[1:], j), (t[:3], x[:3], j), (t, x, j*np.nan)]:
            with self.assertRaises(ValueError):
                estimate(tt, xx, jj)
