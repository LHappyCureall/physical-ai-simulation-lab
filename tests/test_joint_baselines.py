"""V12 analytic comparisons. Synthetic probes use only development fixtures."""
import unittest
import numpy as np

from joint_lab.baselines import inverse_drag, known, v11
from joint_lab.protocol import HORIZON, HZ, PREFIX, STRIDE
from scene_lab.motion_predict import forward
from scene_lab.motion_protocol import TAG_OFFSET, TAG_X, cases, rotation


def commands(n, branches=1):
    a = np.zeros((n, branches, PREFIX+HORIZON, 2), dtype=np.float32)
    a[:, :, :PREFIX, 1] = -3.6
    return a


def rest(model):
    tags = np.array([[-TAG_X*model["width"], TAG_OFFSET],
                     [ TAG_X*model["width"], TAG_OFFSET]])
    return model["center"] + tags @ rotation(model["yaw"]).T


class JointBaselines(unittest.TestCase):
    def test_probe_velocity_carries_into_future(self):
        m = dict(kind="slide", width=.4, yaw=0., center=[0., 0.], axis=[0., -1.], mass=1.)
        tracks = known([m], commands(1))[0, 0]
        # Six coasting ticks follow the 24 driven ticks before the first forecast.
        ticks = PREFIX*STRIDE
        distance = 3.6*(ticks*(ticks+1)/2 + ticks*STRIDE)/HZ**2
        np.testing.assert_allclose(tracks[0], rest(m)+[0., -distance], atol=1e-7)
        np.testing.assert_allclose(tracks[-1], rest(m)+[0., -.41])
        damped = known([dict(m, drag=3.)], commands(1))[0, 0]
        self.assertGreater(damped[-1, 0, 1], tracks[-1, 0, 1])

    def test_fitted_matches_clean_undamped_dynamics(self):
        specs = cases("dev")
        points = np.array([forward(m, rest(m), m["mass"]) for m in specs])
        a = commands(len(specs), 2)
        a[:, 1, PREFIX+8:] = (1., 2.)
        out = v11(points, a)
        self.assertEqual(out.shape, (len(specs), 2, HORIZON, 2, 2))
        np.testing.assert_allclose(out, known(specs, a), atol=2e-5)
        np.testing.assert_array_equal(out[:, 0, :8], out[:, 1, :8])
        self.assertGreater(np.max(np.abs(out[:, 0, 8:]-out[:, 1, 8:])), .01)
        for i, m in enumerate(specs):
            if m["kind"] == "hinge":
                radii = np.linalg.norm(out[i, 0]-m["pivot"], axis=-1)
                limit = m["turn"]*np.deg2rad(115.)
                final = (rest(m)-m["pivot"]) @ rotation(limit).T + m["pivot"]
                np.testing.assert_allclose(radii[-1], radii[0], atol=1e-8)
                np.testing.assert_allclose(out[i, 0, -1], final, atol=1e-8)

    def test_missing_probe_uses_fallback(self):
        missing = np.full((1, 5, 2, 2), np.nan)
        out = v11(missing, commands(1))
        self.assertTrue(np.isfinite(out).all())
        self.assertLess(out[0, 0, 0, 0, 1], 0.)

        np.testing.assert_array_equal(out, inverse_drag(missing, commands(1)))

    def test_damped_slide_recovery(self):
        # Independently sum the damped pulse response for the initial five frames.
        m = dict(kind="slide", width=.35, yaw=0., center=[0., 0.], axis=[0., -1.],
                 mass=1.35, drag=2.7)
        decay = 1.-m["drag"]/HZ
        ticks = np.arange(1, STRIDE*PREFIX+1)
        v = 3.6*decay*(1-decay**ticks)/(HZ*m["mass"]*(1-decay))
        distances = np.r_[0., np.cumsum(v)[STRIDE-1::STRIDE]/HZ]
        points = rest(m) + distances[:, None, None]*np.asarray(m["axis"])
        a = commands(1, 2)
        a[:, 1, PREFIX+1:] = (1., 1.5)
        actual = inverse_drag(points[None], a)
        np.testing.assert_allclose(actual, known([m], a), atol=2e-6)
        self.assertGreater(np.abs(v11(points[None], a)-actual).max(), .05)

    def test_damped_hinge_recovery(self):
        m = dict(next(s for s in cases("dev") if s["kind"] == "hinge"), drag=1.8)
        pivot = np.asarray(m["pivot"])
        radius = m["center"]-pivot
        inertia = m["mass"]*(radius@radius + (m["width"]**2+.022**2)/12)
        angle = omega = 0.
        points = [rest(m)]
        for i in range(PREFIX*STRIDE):
            torque = (rotation(angle) @ radius)[0]*(-3.6)
            omega = (omega + torque/(HZ*inertia))*(1.-m["drag"]/HZ)
            angle += omega/HZ
            if (i+1) % STRIDE == 0:
                points.append(pivot + (points[0]-pivot) @ rotation(angle).T)
        a = commands(1, 2)
        a[:, 1, PREFIX:] = (2., 1.)
        np.testing.assert_allclose(inverse_drag(np.array([points]), a), known([m], a), atol=2e-6)

    def test_invalid_force_or_prefix(self):
        points = np.zeros((1, 5, 2, 2))
        a = commands(1)
        a[0, 0, 0, 1] = 0.
        with self.assertRaises(ValueError):
            v11(points, a)
        with self.assertRaises(ValueError):
            v11(points[:, :-1], commands(1))
        with self.assertRaises(ValueError):
            v11(points, commands(1)[:, :, :-1])
