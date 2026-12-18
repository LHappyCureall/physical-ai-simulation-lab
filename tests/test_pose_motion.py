"""Synthetic V15 rotation, causality and optional PyTorch parity checks."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import HZ
from pose_lab.predict import camera_states, forecast, refresh
from pose_lab.representation import STRIDE, ORIGIN, SCALE, decode, inputs, matrices, records

try:
    import torch
except ImportError:
    torch = None


def fixture(seconds=3):
    rng = np.random.default_rng(15715)
    initial = rng.normal(0., .12, (2, 3, 13))
    initial[..., 2] += .2
    initial[..., 3:7] = Rotation.random(6, random_state=rng).as_quat().reshape(2, 3, 4)
    force = rng.normal(0., .2, (2, seconds*HZ, 3, 3))
    return initial, force


def small_models():
    """Tiny nonconstant GRUs for environments without the training dependencies."""
    rng = np.random.default_rng(15933)

    def network(size, controls, channels, cell, output):
        net = {}
        for name, width, fan_in in [('start.0', 8, size), ('start.2', 8, 8),
                                     (output+'.0', 8, 8), (output+'.2', channels, 8),
                                     ('ih', 24, size+controls), ('hh', 24, 8)]:
            for field, shape in [('weight', (width, fan_in)), ('bias', (width,))]:
                key = (cell+'.'+field+'_'+name+'_l0' if name in ('ih', 'hh')
                       else name+'.'+field)
                net[key] = rng.normal(0., .15, shape).astype('f')
        return net
    return dict(motion=network(45, 9, 27, 'recurrent', 'head'),
                spin=network(30, 3, 3, 'rnn', 'readout'))


class PoseMotionTests(unittest.TestCase):
    def test_six_coordinates_retract_to_proper_rotations(self):
        r = Rotation.from_euler('xyz', [[.7, -.2, 1.1], [3.14, .5, -1.6]]).as_matrix()
        raw = np.column_stack((1.7*r[:, 0], .6*r[:, 1]-.9*r[:, 0]))
        projected = matrices(raw)
        np.testing.assert_allclose(projected, r, atol=1.e-12)
        np.testing.assert_allclose(np.linalg.det(projected), 1., atol=1.e-12)
        np.testing.assert_allclose(projected@projected.transpose(0, 2, 1),
                                   np.broadcast_to(np.eye(3), projected.shape), atol=1.e-12)
        with self.assertRaises(ValueError):
            decode(np.zeros((2, 9)))

    def test_quaternion_sign_invariance_and_no_future_action_leakage(self):
        start, force = fixture()
        negative = start.copy()
        negative[:, 1:, 3:7] *= -1
        altered = force.copy()
        altered[:, 7*STRIDE:, 2, 1] += 3.
        models = small_models()
        for direct in (False, True):
            expected = forecast(start, force, models, direct)
            np.testing.assert_allclose(np.linalg.norm(expected[..., 3:], axis=-1), 1., atol=1.e-12)
            np.testing.assert_allclose(forecast(negative, force, models, direct), expected, atol=1.e-7)
            changed = forecast(start, altered, models, direct)
            np.testing.assert_array_equal(changed[:, :7], expected[:, :7])
            self.assertGreater(abs(changed[:, 7:, :, :3]-expected[:, 7:, :, :3]).max(), 1.e-5)
            self.assertGreater(abs(changed[:, 7:, :, 3:]-expected[:, 7:, :, 3:]).max(), 1.e-5)
        with self.assertRaises(ValueError):
            forecast(start, force[:, :-1], models)

    def test_refresh_scores_boundary_and_skips_incomplete_scene(self):
        start, force = fixture()
        models = small_models()
        prior = forecast(start, force, models)
        updates = np.repeat(start[:, None], 2, axis=1)
        updates[:, 0, :, 0] += .08
        updates[:, 1, :, 0] -= .06
        updates[0, 1, 1, 7] = np.nan
        updates[1, 0, 2, :3] = np.nan
        actual = refresh(start, force, updates, models)
        for i, second in enumerate((1, 2)):
            tick = second*HZ
            frame = tick//STRIDE
            np.testing.assert_array_equal(actual[i, :frame], prior[i, :frame])
            suffix = forecast(updates[i:i+1, second-1], force[i:i+1, tick:], models)
            np.testing.assert_allclose(actual[i, frame:], suffix[0], atol=2.e-7)
            self.assertGreater(abs(actual[i, frame, :, 0]-prior[i, frame, :, 0]).max(), .02)
        with self.assertRaises(ValueError):
            refresh(start, force, updates[:, :1], models)

    def test_camera_burst_uses_only_complete_recent_measurements(self):
        ticks = (HZ*np.arange(1, 6)[:, None]-[2, 1, 0]).ravel()
        poses = np.zeros((15, 3, 7))
        poses[..., 0] = np.arange(15)[:, None]/HZ
        angles = np.arange(15)/HZ
        poses[..., 3:] = Rotation.from_euler('z', angles).as_quat()[:, None]
        poses[::2, :, 3:] *= -1
        poses[0, 1] = np.nan       # One-interval velocity fallback for this body.
        poses[4, 2] = np.nan       # Reject the entire second update.
        images = np.zeros((1, 15))
        fake = dict(rgb=images, depth=images, lut=images[0], ticks=ticks,
                    center=[None], K_tiles=[None], T=None)
        with patch('pose_lab.predict.np.load') as loader, patch(
                'pose_lab.predict.estimate', side_effect=poses):
            loader.return_value.__enter__.return_value = fake
            _, _, updates = camera_states('synthetic')
        self.assertTrue(np.isnan(updates[0, 1]).all())
        valid = updates[0, [0, 2, 3, 4]]
        np.testing.assert_allclose(valid[..., 7], 1., atol=1.e-10)
        np.testing.assert_allclose(valid[..., 12], 1., atol=1.e-10)
        np.testing.assert_array_equal(valid[..., :3], poses[[2, 8, 11, 14], :, :3])

    @unittest.skipIf(torch is None, 'Optional training dependency PyTorch')
    def test_numpy_matches_motion_and_spin_grus(self):
        from pose_lab.motion import Motion
        from pose_lab.spin import Spin

        start, force = fixture()
        x, u = inputs(start[:, None], force)
        f, v = records(x, u)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(15171)
            motion, spin = Motion().eval(), Spin().eval()
            z = motion(torch.from_numpy(x[:, 0]), torch.from_numpy(u)).numpy()
            vectors = spin(torch.from_numpy(f[:, 0]), torch.from_numpy(v)).numpy()
            models = {name: {k: a.numpy() for k, a in m.state_dict().items()}
                      for name, m in [('motion', motion), ('spin', spin)]}
        direct = forecast(start, force, models, direct=True)
        fused = forecast(start, force, models)
        np.testing.assert_allclose(direct, decode(z), atol=1.e-6)
        np.testing.assert_allclose(fused[..., :3], z[..., :3]*SCALE+ORIGIN, atol=1.e-6)
        b, frames = u.shape[:2]
        vectors = vectors.reshape(b, 3, frames, 3).transpose(0, 2, 1, 3)
        original = np.broadcast_to(start[:, None, :, 3:7], fused[..., 3:].shape)
        expected = (Rotation.from_rotvec(vectors.reshape(-1, 3)) *
                    Rotation.from_quat(original.reshape(-1, 4)))
        observed = Rotation.from_quat(fused[..., 3:].reshape(-1, 4))
        self.assertLess((expected.inv()*observed).magnitude().max(), 1.e-6)


if __name__ == '__main__':
    unittest.main()
