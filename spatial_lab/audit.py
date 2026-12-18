"""Recompute V21–22 validation, dynamical tests, rendered observations and planning."""
import argparse
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.protocol import DEV, POOL
from pose_lab.audit import compare, read
from .model import load
from .score import evaluate, KEYS
from .validation import validate_model


def checkpoints(root):
    for rel, sha in read(root/'sources.json').items():
        if digest(root.parent/rel) != sha:
            raise ValueError(f'Changed input {rel}')
    src = root/'training'
    for key, shape in [('s21train', (384, 360, 4, 15)), ('s21val', (48, 360, 4, 15)),
                       ('armtrain', (9216, 10, 3, 15)), ('armval', (288, 10, 3, 15))]:
        with np.load(src/f'{key}_prior.npz') as prior:
            if prior['state'].shape != shape or not np.isfinite(prior['state']).all():
                raise ValueError(f'Invalid prior labels for {key}')
        if key.startswith('arm'):
            continue
        population = set(POOL if key=='s21train' else DEV[:4])
        with np.load(src/f'{key}.npz') as d:
            if d['x'][:, 1:].shape != shape or set(d['ids'].ravel()) != population:
                raise ValueError(f'Wrong population or duration for {key}')
            if not all(np.isfinite(v).all() for v in d.values()):
                raise ValueError('Nonfinite input')
    parent = load(root.parent/'constrained/model/weights.npz')
    for name in ('model', 'control'):
        trace = read(root/name/'train.json')
        best = min(trace['history'], key=lambda r:r['score'])
        w = load(root/name/'weights.npz')
        if (best['step'] != trace['selected'] or trace['history'][-1]['step'] != 10000
                or trace['steps'] != 10000 or trace['impulse'] != (name=='model')
                or trace['frames'] != 360 or trace['seed'] != 21022
                or sum(a.size for k, a in w.items() if k!='gain') != trace['parameters']):
            raise ValueError('Unexpected selection, optimizer or contact mode')
        for k, v in parent.items():
            if k.startswith(('arm_id.', 'free_id.', 'sense.')):
                np.testing.assert_array_equal(w[k], v)
        report = validate_model(src, root.parent, w, trace['impulse'])
        compare(report, read(root/name/'validation.json'), name)
        np.testing.assert_allclose(w['gain'], report['gain'], atol=1.e-5)
        for key in ('xyz_mm', 'deg', 'target_mm', 'target_deg', 'score'):
            np.testing.assert_allclose(report[key], best[key], atol=.025)


def audit(root):
    checkpoints(root)
    for key in KEYS:
        compare(evaluate(root, key), read(root/f'scores/{key}.json'), key)
        print('Recomputed', key, flush=True)
    print('V21/V22 verified. Two continuations, 84 free worlds and PhysX replays, '
          '384 paddle trials, eight RGB-D sequences and 48 robot runs.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    audit(parser.parse_args().root)
