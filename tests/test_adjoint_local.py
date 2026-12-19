"""Independent angular-impulse and work-balance checks for the local contact audit."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from adjoint_lab import local
    from coupled_lab.model import rollout
    from recursive_lab.engine import Residual
    from recursive_lab.model import poses
    from unified_lab.shapes import catalog, offsets


def blank(ticks=2):
    raw = np.zeros((1, ticks+1, 2, 13))
    raw[..., 6] = 1.
    return raw


@unittest.skipIf(torch is None, 'Requires CPU PyTorch')
class AdjointLocalTests(unittest.TestCase):
    def test_angular_impulse_uses_recorded_spin_and_rotated_inertia(self):
        a = blank()
        a[..., 3:7] = Rotation.from_rotvec([0., 0., np.pi/2]).as_quat()
        # Identical poses, distinct measured spins. A pose difference would be zero.
        a[..., 11] = np.array([1., 3., 5.])[None, :, None]
        inertia = np.broadcast_to(np.diag([.003, .001, .002]), (1, 2, 3, 3))
        truth = local._reference(a, inertia)
        np.testing.assert_allclose(truth[-1][0, :, 0, 1], [.003, .009, .015])
        b = a.copy()
        b[..., 11] = 1.
        pred = local._reference(b, inertia)
        error = local._errors(pred, truth)
        np.testing.assert_allclose(error['impulse_Nms'], [[.006, .012]])
        np.testing.assert_allclose(error['step_impulse_Nms'], [[.006, .006]])
        np.testing.assert_allclose(error['spin_rad_s'], [[2., 4.]])
        np.testing.assert_allclose(error['angle_deg'], 0.)

    def test_scene_transfer_signed_drive_and_gravity(self):
        a = blank()
        a[0, 0, 0, 7] = 2.
        a[0, 1, 1, 12] = 2.
        a[0, 2, 1, 12] = 2.
        a[0, 2, 1, 0] = .5
        a[0, 2, 1, 2] = .1
        force = np.zeros((1, 2, 2, 3))
        force[0, 1, 1, 0] = 2.
        trajectory = local._reference(a, np.broadcast_to(np.eye(3), (1, 2, 3, 3)))
        signed = local._balance(trajectory, force, np.ones((1, 2)))
        # Two joules move from one body to the other's spin, then one joule
        # of drive work raises potential by 0.981 J.
        np.testing.assert_allclose(signed, [[0., -.019]], atol=1.e-12)
        report = local._work_report(np.array([[.1, -.2], [-.2, .4]]))
        self.assertAlmostEqual(report['mean_positive_J'], .125)
        self.assertAlmostEqual(report['sum_positive_J_per_window'], .25)
        self.assertAlmostEqual(report['net_positive_J_per_window'], .1)

    def test_two_onsets_resample_as_one_world(self):
        v = np.array([[1., 2.], [3., 4.], [2., 4.], [4., 8.]])
        data = {'impulse_Nms': v, 'step_impulse_Nms': v}
        report = local._by_world(data, v, np.zeros_like(v))
        np.testing.assert_allclose(report['impulse_Nms'], [3., 6.])
        np.testing.assert_allclose(report['mean_step_impulse_Nms'], [2.5, 4.5])
        np.testing.assert_allclose(report['work_signed_mae_J'], [2.5, 4.5])

    def test_integrated_path_matches_forecast_poses(self):
        s = blank()[:, 0]
        s[..., 0] = [-.08, .08]
        s[..., 2] = .118
        s[..., 7] = [.4, -.4]
        layout = [offsets(catalog()[i]) for i in (11, 3)]
        weights = {k: t.numpy() for k, t in Residual().state_dict().items()}
        f = np.random.default_rng(29).normal(0., .1, (1, 24, 2, 3))
        z = np.zeros((1, 2, 8))
        expected = rollout(s, f, layout, weights, z, mode='adaptive', stride=2)
        initial, shape = local.rigid(s, layout, z)
        with torch.no_grad():
            path = local._trajectory(initial, shape, .5*(f[:, ::2]+f[:, 1::2]), weights)
        actual = poses(path[0][:, 1:], path[1][:, 1:])
        np.testing.assert_allclose(actual, expected, atol=1.e-12)


if __name__ == '__main__':
    unittest.main()
