"""V17 pinhole renderer and camera archive tests, independent of Kit and PhysX."""
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from object_lab.atlas import read
from object_lab.observations import (
    COLORS, burst_states, decode, encode, estimate, observe, scan, schedule,
)
from object_lab.visual_score import refreshed, stabilize
from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ


GRIDS = (
    [(0, 0), (0, 1), (0, 2), (0, 3), (1, 1)],
    [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 1)],
    [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 3)],
    [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)],
    [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 2)],
)
CELLS = tuple((g-np.mean(g, axis=0))*CELL for g in GRIDS)
SIDE = 704
CROP = np.array([(j*SIDE, i*(SIDE+48)) for i in range(2) for j in range(4)])
CENTER = (CROP+[352, 352]-[1408, 728])*[1/SIDE, -1/SIDE]
K = np.array([[5632., 0., 1407.5], [0., 5632., 727.5], [0., 0., 1.]])
T = np.diag([1., -1., -1., 1.])
T[2, 3] = 8.15
TILES = np.tile(K, (8, 1, 1))
TILES[:, :2, 2] -= CROP


def render(tile=0, count=5, tumble=False):
    """Trace rays against local boxes on one off-axis atlas tile."""
    intrinsic = TILES[tile]
    extrinsic = T.copy()
    extrinsic[:2, 3] -= CENTER[tile]
    eye = extrinsic[:3, 3]
    centers = np.zeros((count, 3))
    centers[:, 0] = np.linspace(-.32, .32, count)
    centers[:, 2] = .205 if tumble else FLOOR+HEIGHT/2
    rotations = [[0, 0, 179], [0, 180, -58], [90, 0, -24], [51, 37, 63], [0, -90, -32]]
    R = Rotation.from_euler('xyz', rotations[:count] if tumble else np.zeros((count, 3)), degrees=True)
    truth = np.column_stack((centers, R.as_quat()))
    rgb = np.zeros((SIDE, SIDE, 3), np.uint8)
    depth = np.full((SIDE, SIDE), np.inf)
    half = .5*np.array([CELL, CELL, HEIGHT])
    for cells, center, rot, color in zip(CELLS, centers, R.as_matrix(), COLORS):
        p = intrinsic@extrinsic[:3, :3].T@(center-eye)
        u, v = np.rint(p[:2]/p[2]).astype(int)
        roi = np.s_[v-60:v+60, u-60:u+60]
        y, x = np.mgrid[roi]
        rays = np.stack((x, y, np.ones_like(x)), -1)@(extrinsic[:3, :3]@np.linalg.inv(intrinsic)).T
        origin = (eye-center)@rot
        direction = rays@rot
        for cell in cells:
            delta = np.r_[cell, 0.]-origin
            with np.errstate(divide='ignore'):
                lo, hi = (delta-half)/direction, (delta+half)/direction
            near = np.minimum(lo, hi).max(-1)
            far = np.maximum(lo, hi).min(-1)
            mask = (near < far) & (near < depth[roi])
            depth[roi][mask] = near[mask]
            rgb[roi][mask] = (color**(1/2.2)*240).astype(np.uint8)
    depth[~np.isfinite(depth)] = 0.
    return rgb, depth.astype('f'), intrinsic, extrinsic, truth


def archive(**fields):
    buf = BytesIO()
    np.savez(buf, **fields)
    buf.seek(0)
    return buf


class ObjectVisionTests(unittest.TestCase):
    def test_scan_and_tumbling_recovery(self):
        for count in (3, 5):
            with self.subTest(count=count):
                layout = scan(*render(count=count)[:-1], count)
                self.assertEqual(len(layout), count)
                for actual, expected in zip(layout, CELLS):
                    np.testing.assert_allclose(actual, expected, atol=1.e-10)
                *inputs, truth = render(count=count, tumble=True)
                pose = estimate(*inputs, layout)
                delta = Rotation.from_quat(pose[:, 3:]).inv()*Rotation.from_quat(truth[:, 3:])
                self.assertLess(np.rad2deg(delta.magnitude()).max(), 2.)
                self.assertLess(np.linalg.norm(pose[:, :3]-truth[:, :3], axis=1).max(), .0015)

    def test_missing_blue_is_not_filled(self):
        rgb, depth, K0, T0, _ = render()
        rgb[:, 540:] = 0
        with self.assertRaises(ValueError):
            scan(rgb, depth, K0, T0)
        pose = estimate(rgb, depth, K0, T0, CELLS)
        self.assertTrue(np.isnan(pose[-1]).all())
        self.assertTrue(np.isfinite(pose[:-1]).all())

    def test_sparse_decode_calibration_and_provenance(self):
        tiles, count = [], 5
        for i in range(8):
            rgb, depth, _, _, _ = render(tile=i, count=count)
            ids = np.flatnonzero(depth).astype('uint32')
            tiles.append((ids, rgb.reshape(-1, 3)[ids], depth.ravel()[ids]))
        ptr = np.cumsum([0]+[len(row[0]) for row in tiles]*3, dtype=np.int64)
        data = encode(ptr, *(np.concatenate(t) for t in zip(*(tiles*3))))
        for i, original in enumerate(tiles):
            for a, b in zip(decode(data, 16+i), original):
                np.testing.assert_array_equal(a, b)
        rgb, depth, *_ = render()
        data.update(count=count, scan_rgb=rgb, scan_depth=depth, ticks=schedule(25),
                    K=K, T=T, K_tiles=TILES, crop_xy=CROP, center=CENTER,
                    source_sha256='recording', hz=HZ, burst_hz=5, z=.15)
        layout, ticks, poses, states = observe(archive(**data), 'recording', 25)
        np.testing.assert_array_equal(ticks, [21, 23, 24])
        self.assertEqual(len(layout), 5)
        self.assertEqual(poses.shape, (8, 3, 5, 7))
        self.assertEqual(states.shape, (8, 1, 5, 13))
        np.testing.assert_allclose(states[..., 7:], 0., atol=1.e-8)
        with self.assertRaises(ValueError):
            observe(archive(**data), 'wrong', 25)
        with self.assertRaises(ValueError):
            observe(archive(**dict(data, center=CENTER+.002)), 'recording', 25)
        with self.assertRaises(ValueError):
            observe(archive(**dict(data, ticks=[21, 23, 25])), 'recording', 25)

    def test_no_future_samples_and_motion_gates(self):
        poses = np.zeros((1, 6, 5, 7))
        poses[..., 6] = 1.
        poses[0, :3, :, 0] = np.array([0., .004, .006])[:, None]
        poses[0, 0, 2] = np.nan
        states = burst_states(poses)
        np.testing.assert_allclose(states[0, 0, :, 7], .24)
        poses[:, 3:] = np.nan
        np.testing.assert_array_equal(burst_states(poses)[:, 0], states[:, 0])
        self.assertTrue(np.isnan(burst_states(poses)[:, 1]).all())
        poses[0, 2, 1, 3:] = [1., 0., 0., 0.]
        self.assertTrue(np.isnan(burst_states(poses)).all())

    def test_refresh_after_boundary_and_rejection(self):
        initial = np.zeros((2, 5, 13))
        initial[..., 6] = 1.
        initial[..., 2] = .2
        controls = np.zeros((2, 120, 5, 3))
        z = np.zeros((2, 5, 8))
        z[1, :, 0] = .01
        updates = np.repeat(initial[:, None], 4, axis=1)
        updates[..., 0] = np.array([.1, .2, .3, .4])[None, :, None]
        updates[0, 1, 0] = np.nan

        def predict(state, force, layout, model, features):
            steps = force.shape[1]//12
            pose = np.repeat(state[:, None, :, :7], steps, axis=1)
            pose[..., 0] += features[:, None, :, 0]
            return pose, None, None

        with patch('object_lab.visual_score.forecast', side_effect=predict):
            out = refreshed(initial, controls, CELLS, {}, z, updates, 5)
        # The sample at 200 ms belongs to the previous segment. Missing
        # bursts extend the preceding forecast for the entire world.
        np.testing.assert_allclose(out['hold'][0, :, 0, 0],
                                   [0, 0, .1, .1, .1, .1, .3, .3, .4, .4])
        np.testing.assert_allclose(out['raw'][1, :, 2, 0],
                                   [.01, .01, .11, .11, .21, .21, .31, .31, .41, .41])
        np.testing.assert_allclose(out['raw'], out['inertial'])

    def test_inertial_prior_expires_after_two_samples(self):
        initial = np.zeros((2, 5, 13))
        initial[..., 2] = .8
        initial[..., 6] = 1.
        initial[..., 12] = 2.
        raw = np.repeat(initial[:, None, :, :7], 4, axis=1)
        out = stabilize(initial, raw, CELLS)
        np.testing.assert_allclose(out[:, 0, :, 5], np.sin(.1))
        np.testing.assert_allclose(out[:, 1, :, 5], np.sin(.2))
        np.testing.assert_array_equal(out[:, 2:], raw[:, 2:])
        np.testing.assert_array_equal(out[..., :3], raw[..., :3])

    def test_replay_shape_contract(self):
        state = np.zeros((8, 49, 5, 13))
        state[..., 6] = 1.
        ids = np.tile(np.arange(5), (8, 1))
        layout, samples, ticks = read(archive(state=state, ids=ids))
        self.assertEqual(len(layout), 5)
        self.assertEqual(samples.shape, (8, 3, 5, 7))
        np.testing.assert_array_equal(ticks, [21, 23, 24])
        self.assertEqual(len(schedule(HZ*12)), 177)
        ids[-1, 0] = 2
        with self.assertRaises(ValueError):
            read(archive(state=state, ids=ids))


if __name__ == '__main__':
    unittest.main()
