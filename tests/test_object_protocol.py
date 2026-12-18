"""Pure NumPy protocol and raw-evidence checks. No Isaac Sim installation required."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from object_lab import check, protocol
from object_lab.physx import _neighbors, _unpack


class ObjectProtocolTests(unittest.TestCase):
    def test_shapes_friction_and_probe_commands(self):
        self.assertTrue(set(protocol.POOL).isdisjoint(protocol.DEV+protocol.TEST))
        self.assertTrue(set(protocol.DEV).isdisjoint(protocol.TEST))
        for split, residue in [('train3', 0), ('val3', 3), ('test3', 7), ('armval', 3)]:
            with patch.dict(protocol.SPLITS, {split: (4, 3, 1, 701)}):
                data = protocol.make(split)
            np.testing.assert_array_equal(np.rint(data['props'][..., 1]*1000) % 10, residue)
            self.assertTrue(np.all(data['props'][..., 0] > 0))
            for ids in data['ids']:
                self.assertEqual(len(set(ids)), 3)
            if split.startswith('arm'):
                self.assertFalse(data['probe_force'].any())
                self.assertFalse(np.array_equal(data['cmd'], data['probe_cmd']))
            else:
                self.assertTrue(np.all(data['probe_force'][:, :5, :, 0] > 0))
                self.assertFalse(data['probe_force'][:, 5:].any())
            self.assertFalse(np.array_equal(data['probe0'], data['state0']))

    def test_shuffled_sensors_and_reciprocal_contacts(self):
        rng = np.random.default_rng(3307)
        for n in range(2, 9):
            order = rng.permutation(2*n)
            impulses = np.zeros((3, 2*n, n, 3), 'f')
            # World 1, pair 0 and n-1, two reporting directions over two ticks.
            impulses[:2, n, n-2, 0] = .25
            impulses[:2, 2*n-1, 0, 1] = .125
            impulses[1, 0, -1, 2] = .03125
            if n > 2:
                impulses[1, n, 0, 0] = .0625
            pair, push = _unpack(impulses[:, order], order, 2, n, _neighbors(n))
            np.testing.assert_array_equal(pair[1, :, 0, n-1], [.25, .25, 0])
            self.assertEqual(push[0, 1, 0], .03125)
            counts = check._contacts(pair, push)
            self.assertEqual(counts['pair_ticks'], 2+int(n > 2))
            self.assertEqual(counts['pair_starts'], 1+int(n > 2))
            self.assertEqual(counts['simultaneous_ticks'], int(n > 2))
            self.assertEqual(counts['push_ticks'], 1)

    def test_airborne_velocity_requires_correct_mass(self):
        s = np.zeros((1, 2, 2, 13), 'f')
        s[..., 2] = .24
        force = np.zeros((1, 1, 2, 3), 'f')
        force[..., 0] = 1.
        mass = np.array([[.25, .125]], 'f')
        s[:, 1, :, 7] = (1-.05/120)/(mass*120)
        s[:, 1, :, 9] = -(1-.05/120)*9.81/120
        s[:, 1, :, :3] += s[:, 1, :, 7:10]/120
        pair, push = np.zeros((1, 1, 2, 2)), np.zeros((1, 1, 2))
        self.assertEqual(check._flight(s, force, mass, pair, push), 2)
        with self.assertRaisesRegex(ValueError, 'free-flight'):
            check._flight(s, force, mass[:, ::-1], pair, push)


class ArchiveTests(unittest.TestCase):
    """Create a small array fixture to isolate each layer of the archive checks."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        split = patch.dict(protocol.SPLITS, {'armval': (2, 3, 1, 42)})
        split.start()
        self.addCleanup(split.stop)
        self.arrays = a = protocol.make('armval')
        for prefix, seed in [('', 'state0'), ('probe_', 'probe0')]:
            a[prefix+'state'] = np.repeat(a[seed][:, None], 121, axis=1)
            a[prefix+'pair'] = np.zeros((2, 120, 3, 3), 'f')
            a[prefix+'push'] = np.zeros((2, 120, 3), 'f')
            a[prefix+'tcp'] = a[prefix+'paddle'].copy()
        self.info = dict(worlds=2, objects=3, ticks=120, probe_ticks=120, walls=False,
                         pair_worlds=0, pushed_worlds=0, probe=dict(pair_worlds=0, pushed_worlds=0))
        self.meta = dict(physics_hz=120, floor_z_m=.1, gravity_m_s2=9.81,
                         paddle_size_m=[.024, .052, .014], smoke=False, solver='TGS', device='cpu',
                         files={'armval.npz': self.info})

    def save(self):
        path = self.root/'armval.npz'
        np.savez_compressed(path, **self.arrays)
        self.info.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (self.root/'manifest.json').write_text(json.dumps(self.meta), encoding='utf8')
        return path

    def test_counts_and_integrity(self):
        self.arrays['probe_push'][0, 25:27, 0] = .01
        self.info['probe']['pushed_worlds'] = 1
        path = self.save()
        stats = check.validate(self.root, 'armval')
        self.assertEqual(stats['worlds'], 2)
        self.assertEqual(stats['probe']['push_ticks'], 2)
        self.assertEqual(stats['push_ticks'], 0)
        json.dumps(stats, allow_nan=False)
        with path.open('r+b') as stream:
            stream.write(b'!!')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            check.validate(self.root, 'armval')

    def test_seeded_inputs_checked_even_if_rehashed(self):
        for name in ('ids', 'props', 'force', 'probe_force', 'paddle', 'probe_paddle',
                     'state0', 'probe0', 'cmd', 'probe_cmd'):
            with self.subTest(name=name):
                original = self.arrays[name].copy()
                self.arrays[name].flat[0] += 1
                self.save()
                with self.assertRaisesRegex(ValueError, 'Protocol mismatch'):
                    check.validate(self.root, 'armval')
                self.arrays[name] = original

    def test_invalid_measurements_and_reset(self):
        for key, index, value, message in [
                ('probe_state', (0, 0, 0, 0), .2, 'initial state'),
                ('state', (0, 2, 0, 6), 2., 'Non-unit'),
                ('tcp', (1, 8, 2), .5, 'paddle'),
                ('probe_tcp', (1, 8, 2), np.nan, 'Invalid'),
                ('pair', (0, 20, 0, 1), .01, 'Asymmetric'),
                ('probe_pair', (0, 20, 1, 1), .01, 'Self-contact'),
                ('push', (1, 5, 1), -.2, 'Negative'),
                ('push', (1, 5, 1), .2, 'manifest')]:
            with self.subTest(key=key, message=message):
                original = self.arrays[key][index]
                self.arrays[key][index] = value
                self.save()
                with self.assertRaisesRegex(ValueError, message):
                    check.validate(self.root, 'armval')
                self.arrays[key][index] = original

    def test_no_smoke_results_as_evaluation(self):
        self.meta['smoke'] = True
        self.save()
        with self.assertRaisesRegex(ValueError, 'Smoke'):
            check.validate(self.root, 'armval')


if __name__ == '__main__':
    unittest.main()
