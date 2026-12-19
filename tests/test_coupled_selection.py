"""Validate the paired training protocol without loading published trajectories."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from coupled_lab.selection import _checkpoint
    from recursive_lab.engine import Residual


def trace():
    rows = []
    for step in range(1, 2881):
        if step % 144 and step not in (100, 500, 1000, 2000):
            continue
        decays = sum(step >= int(2880*k) for k in (.4, .7, .9))
        mm = .5 if step == 1000 else 1.
        rows.append(dict(step=step, mm=mm, deg=2., spin=3., score=5.+mm,
                         rate=float(np.float32(.0015/4**decays))))
    return dict(seed=27028, dt=1/60, steps=2880, streams=48, crops=80, horizon=6,
                reset=False, seconds=72, train_worlds=192, parameters=2516,
                rotation_weight=2., spin_weight=.012, selected=1000, history=rows,
                selection='200 ms validation mm + degrees + rad/s')


@unittest.skipIf(torch is None, 'Requires CPU PyTorch')
class CoupledSelectionTests(unittest.TestCase):
    def test_loss_weights_history_and_best_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            metadata = root/'train.json'
            net = Residual()
            arrays = {name: x.numpy() for name, x in net.state_dict().items()}
            np.savez(root/'weights.npz', **arrays)
            base = trace()
            metadata.write_text(json.dumps(base), encoding='utf8')
            model, best = _checkpoint(root, 2., .012)
            self.assertEqual(best['step'], 1000)
            self.assertFalse(model.training)
            with self.assertRaisesRegex(ValueError, 'rotation_weight'):
                _checkpoint(root, 1., .004)
            control = dict(base, rotation_weight=1., spin_weight=.004)
            metadata.write_text(json.dumps(control), encoding='utf8')
            _, selected = _checkpoint(root, 1., .004)
            self.assertEqual(selected, best)
            for field, value in [('seed', 1), ('selected', 2880), ('history', base['history'][:-1]),
                                 ('spin_weight', .005), ('parameters', 2560)]:
                metadata.write_text(json.dumps(dict(base, **{field: value})), encoding='utf8')
                with self.subTest(field=field), self.assertRaises(ValueError):
                    _checkpoint(root, 2., .012)
            metadata.write_text(json.dumps(base), encoding='utf8')
            arrays['0.weight'][0, 0] = np.nan
            np.savez(root/'weights.npz', **arrays)
            with self.assertRaisesRegex(ValueError, 'parameters'):
                _checkpoint(root, 2., .012)

    def test_tampered_learning_rate_or_metric(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for field in ('rate', 'score', 'mm'):
                base = trace()
                base['history'][0][field] *= .5
                (root/'train.json').write_text(json.dumps(base), encoding='utf8')
                with self.subTest(field=field), self.assertRaises(ValueError):
                    _checkpoint(root, 2., .012)


if __name__ == '__main__':
    unittest.main()
