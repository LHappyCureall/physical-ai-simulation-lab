"""Synthetic V25 impact windows and identical-state preconditioner diagnostics."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

try:
    import torch
    from implicit_lab import local
except ImportError:
    torch = None


def fixture():
    s = np.zeros((3, 5, 13))
    s[..., 6] = 1.
    f = np.zeros((3, 24, 5, 3))
    f[..., 0] = np.arange(24)[None, :, None]*.001
    z = np.zeros((3, 5, 8))
    target = np.repeat(s[:, None, :, :7], 12, axis=1)
    target[..., 0] = np.arange(1, 13)[None, :, None]*.001
    return s, f, (None,)*5, z, target, np.array([1, 2, 1]), {}


def stub(state, force, layout, weights, code, mode, *, stride, stats):
    size = len(force)
    t = force.shape[1]//stride
    predictions = np.repeat(state[:, None, :, :7], t, axis=1)
    count = size*t
    refined = count if mode == 'fine' else size if mode == 'adaptive' else 0
    info = dict(steps=count, refined=refined, solves=count+refined, initial_mean=.02,
                residual_mean=.001, unconverged=np.int64(1), pair_points=3, multi_pairs=1)
    return predictions, {} if mode == 'explicit' else info


@unittest.skipIf(torch is None, 'Requires CPU PyTorch')
class ImplicitLocalTests(unittest.TestCase):
    def test_identical_starts_and_truncated_commands(self):
        args = fixture()
        calls = []

        def trace(s, f, layout, w, z, mode, *, stride, stats):
            calls.append((mode, f.shape[1]))
            np.testing.assert_array_equal(s, args[0])
            np.testing.assert_array_equal(f, args[1][:, :f.shape[1]])
            np.testing.assert_array_equal(z, args[3])
            self.assertEqual(stride, 2)
            self.assertTrue(stats)
            result = stub(s, f, layout, w, z, mode, stride=stride, stats=stats)
            # A caller mutating its local input cannot affect the next run.
            s.fill(1.)
            f.fill(-1.)
            z.fill(-1.)
            return result

        methods, first = local._compare(trace, *args)
        self.assertEqual(set(methods), {'fixed', 'unscaled', 'adaptive', 'tight', 'explicit', 'fine'})
        self.assertEqual({mode for mode, steps in calls if steps == 2}, {'unscaled', 'fixed'})
        self.assertEqual(first['fixed']['steps'], 3)
        self.assertEqual(methods['fine']['solver']['solves'], 72)
        self.assertEqual(methods['explicit']['solver'], {})
        for result in methods.values():
            for step in (1, 2, 12):
                self.assertAlmostEqual(result[f'step_{step}']['xyz_mm'], step)
                self.assertAlmostEqual(result['impacts']['2'][f'step_{step}']['angle_deg'], 0.)
        json.dumps([methods, first], allow_nan=False)

    def test_future_dependence_and_bad_counts_rejected(self):
        def leaking(*args, **kwargs):
            pred, info = stub(*args, **kwargs)
            pred[..., 0] += args[1].shape[1]*.001
            return pred, info

        with self.assertRaisesRegex(ValueError, 'truncating'):
            local._compare(leaking, *fixture())
        _, info = stub(*fixture()[:3], {}, fixture()[3], 'adaptive', stride=2, stats=True)
        info['solves'] += 1
        with self.assertRaisesRegex(ValueError, 'step counts'):
            local._info(info, 36, 'adaptive')

    def test_window_slicing_without_true_property_labels(self):
        with TemporaryDirectory() as temp:
            src = Path(temp)
            path = src/'i25five.npz'
            pair = np.zeros((1, 64, 5, 5))
            pair[0, [4, 5, 15, 30, 45], 0, 1] = .005
            state = np.zeros((1, 65, 5, 13))
            state[..., 0] = np.arange(65)[None, :, None]
            state[..., 6] = 1.
            np.savez(path, state=state, pair=pair, ids=np.arange(5)[None],
                     force=state[:, :-1, :, :3], probe_state=np.zeros((1, 121, 5, 13)),
                     probe_force=np.zeros((1, 120, 5, 3)))
            meta = {'files': {path.name: {'sha256': local._digest(path)}}}
            (src/'manifest.json').write_text(json.dumps(meta), encoding='utf8')
            with patch.object(local, 'load_weights', return_value={}), patch.object(
                    local, 'identify', return_value=np.zeros((1, 5, 8))):
                _, world, event, initial, f, _, _, target = local._sample(src)
            np.testing.assert_array_equal(world, [0, 0])
            np.testing.assert_array_equal(event, [1, 2])
            np.testing.assert_array_equal(initial[:, 0, 0], [2, 28])
            np.testing.assert_array_equal(f[1, :, 0, 0], np.arange(28, 52))
            np.testing.assert_array_equal(target[:, 0, 0, 0], [4, 30])
            np.testing.assert_array_equal(target[:, -1, 0, 0], [26, 52])
            path.write_bytes(b'altered')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                local._sample(src)


if __name__ == '__main__':
    unittest.main()
