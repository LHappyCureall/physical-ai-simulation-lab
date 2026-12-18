"""Check released V14 graph data, full-rate scores and optical updates from saved pixels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from impact_lab.audit import compare
from impact_lab.rollout import read
from .data import checked, extract
from .feedback import arm_trial, models
from .score import SPLITS, retrospective, run


def audit(root):
    def load(path):
        return json.loads(path.read_text(encoding='utf8'))
    data = root/'data'
    for stem, field in [('train', 'path_mm'), ('mix', 'val_path_mm')]:
        meta = load(root/f'models/{stem}.json')
        if (min(meta['history'], key=lambda x: x[field])['step'] != meta['selected']
                or meta['history'][-1]['step'] != meta['steps']):
            raise ValueError('Checkpoint selection does not match training trace')
    base, methods = models(root)
    dev = root/'training'
    expected = extract(*checked(dev, 'val'), base)
    with np.load(dev/'val_graphs.npz') as graphs:
        for key, value in expected.items():
            np.testing.assert_allclose(graphs[key], value, atol=1e-6)
    left, right = [read(data/f'{k}.npz') for k in ('test', 'rapid')]
    np.testing.assert_array_equal(left[0][:, :49], right[0][:, :49])
    np.testing.assert_array_equal(left[1], right[1])
    for norm in [lambda x: x, lambda x: np.linalg.norm(x, axis=-1)]:
        a, b = (norm(entry[2].astype(float).reshape(len(entry[1]), -1, 48, 4, 2)).sum(2)
                for entry in (left, right))
        np.testing.assert_allclose(a, b, rtol=0, atol=1.e-10)
    atlas = load(data/'atlas.json')
    if atlas['smoke'] or set(atlas['files']) != {'rapid_camera.npz', 'test_camera.npz'}:
        raise ValueError('Expected two complete RGB-D sets')
    for key, info in atlas['files'].items():
        with (data/key).open('rb') as raw:
            if hashlib.file_digest(raw, 'sha256').hexdigest() != info['sha256']:
                raise ValueError('Bad RGB-D digest')
    def check(key, computed):
        compare(computed, load(root/f'scores/{key}.json'), key)
    for split in SPLITS:
        check(split, run(split, data, root, base, methods))
    check('retrospective', retrospective(root.parent/'impact/data', base, methods))
    arm, _ = arm_trial(data/'arm.npz', base, methods)
    check('arm', arm)
    launch = load(data/'launch.json')
    with np.load(data/'arm.npz') as z:
        np.testing.assert_allclose(z['paddle'].sum(), launch['paddle_Ns'])
        np.testing.assert_allclose(z['contact'].sum(0), launch['pairs_Ns'])
        np.testing.assert_array_equal(z['ticks'], np.arange(len(z['rgb']))*8)
        np.testing.assert_array_equal(np.where(z['paddle'].sum(1) > 1.e-7)[0][-1]+1, z['last_contact'])
        if np.ptp(z['q'], axis=0).max() < .01 or not arm['start'] < arm['shared_states'][0]:
            raise ValueError('Missing moving arm or post-launch collision')
    print('V14 verified. Graphs, 352 forecasts per method, 16 RGB-D sequences and Panda stroke.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    audit(p.parse_args().root)
