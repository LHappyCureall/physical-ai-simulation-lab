"""Recompute the V13 public scorecards and the twelve replay selections on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np

from .score import evaluate, SPLIT_NAMES, validate
from .diagnose import diagnostics
from .rollout import weights
from .protocol import BLOCK


def compare(actual, expected, path):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f'Different keys in {path}')
        for k in expected:
            compare(actual[k], expected[k], f'{path}/{k}')
    elif isinstance(expected, (int, str)):
        if actual != expected:
            raise ValueError(f'Value mismatch in {path}')
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1.e-4, err_msg=path)


def audit(root):
    models, source = root/'models', root/'data'
    for stem, metric in [('contact', 'validation_path_mm'), ('mix', 'val_path_mm')]:
        history = json.loads((models/f'{stem}.json').read_text())
        step = min(history['history'], key=lambda h: h[metric])['step']
        if step != history['selected'] or history['history'][-1]['step'] != history['steps']:
            raise ValueError('Incorrect checkpoint selection')
    validate(root/'training', 'val')
    paired = []
    for name in ('test', 'rapid'):
        s, a, f = validate(source, name)
        blocks = f.reshape(len(f), -1, BLOCK, a.shape[1], 2).astype(float)
        paired.append((s[:, 0], a, blocks.sum(2), np.linalg.norm(blocks, axis=-1).sum(2)))
    for x, y in zip(*paired):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-9)
    cases = []
    for name, scores, records in evaluate(source, models, SPLIT_NAMES):
        expected = json.loads((root/name/'scores.json').read_text(encoding='utf8'))
        compare(scores, expected, name)
        cases.append(records)
    with np.load(root/'viewer.npz') as viewer:
        if set(viewer.files) != set(cases[0]):
            raise ValueError('Unexpected fields in viewer archive')
        for k in viewer.files:
            values = np.concatenate([case[k] for case in cases])
            if viewer[k].dtype.kind == 'f':
                np.testing.assert_allclose(viewer[k], values, atol=1.e-5, err_msg=k)
            else:
                np.testing.assert_array_equal(viewer[k], values, err_msg=k)
    posthoc = json.loads((root/'diagnostics.json').read_text())
    model = weights(models/'contact.npz')
    for name in SPLIT_NAMES:
        compare(diagnostics(root, name, model), posthoc[name], name+'/diagnostics')
    print('V13 verified. Three scorecards, matched force budgets, diagnostics and twelve examples.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    audit(p.parse_args().root)
