"""Verify V15 training selection, physics inputs, rendered observations and robot decisions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .predict import forecast
from .push import load, training_data
from .representation import inputs
from .score import archive, distance, evaluate, paddle


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def compare(actual, saved, label):
    if isinstance(saved, dict):
        if not isinstance(actual, dict) or set(actual) != set(saved):
            raise ValueError(f'Field mismatch in {label}')
        for k in saved:
            compare(actual[k], saved[k], f'{label}.{k}')
    elif isinstance(saved, list):
        if len(actual) != len(saved):
            raise ValueError(f'Length mismatch in {label}')
        if saved and all(isinstance(item, float) for item in saved):
            np.testing.assert_allclose(actual, saved, atol=.001, rtol=1e-5, err_msg=label)
        else:
            for i, item in enumerate(saved):
                compare(actual[i], item, f'{label}[{i}]')
    elif isinstance(saved, float):
        np.testing.assert_allclose(actual, saved, atol=.001, rtol=1e-5, err_msg=label)
    elif actual != saved:
        raise ValueError(f'{label} changed from {saved} to {actual}')


def camera_files(src, splits):
    atlas = read(src/'atlas.json')
    files = atlas['files']
    if (atlas['smoke'] or atlas['worlds'] != list(range(8))
            or set(files) != {f'{key}_camera.npz' for key in splits}):
        raise ValueError('Unexpected camera split')
    for filename, spec in files.items():
        with (src/filename).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != spec['sha256']:
                raise ValueError(f'Corrupt RGB-D archive {filename}')
        with np.load(src/filename) as data:
            np.testing.assert_array_equal(data['ticks'], atlas['ticks'])
            if str(data['source_sha256']) != spec['source_sha256']:
                raise ValueError('Unexpected RGB-D source')


def checkpoints(root):
    dev = root/'training'
    models, selected = {}, {}
    for key, count in [('motion', 60000), ('spin', 40000), ('push', 40000)]:
        folder = root/'models'/key
        models[key] = load(folder/'weights.npz')
        meta = read(folder/'train.json')
        best = min(meta['history'], key=lambda row: row['score'])
        if (meta['selected'] != best['step'] or meta['steps'] != count
                or meta['history'][-1]['step'] != count
                or sum(w.size for w in models[key].values()) != meta['parameters']):
            raise ValueError(f'Invalid training trace for {key}')
        selected[key] = best['score']

    s, f, _, _, digest = archive(dev, 'val')
    with np.load(dev/'val_camera.npz') as z:
        if str(z['source_sha256']) != digest:
            raise ValueError('Wrong validation camera source')
    for stem, keys, expected in [('val_motion', 'xu', inputs(s, f)),
                                  ('armval_push', 'xy', training_data(dev, 'armval'))]:
        with np.load(dev/f'{stem}.npz') as z:
            for key, value in zip(keys, expected):
                np.testing.assert_allclose(z[key], value, atol=1.e-6)
    for stem, count in [('train_motion', 2112), ('armtrain_push', 6144)]:
        with np.load(dev/f'{stem}.npz') as z:
            if any(len(x) != count or not np.isfinite(x).all() for x in z.values()):
                raise ValueError(f'Bad training array in {stem}')
    target = s[:, 12::12, :, :7]
    xyz, deg = distance(forecast(s[:, 0], f, models, direct=True), target)
    _, spin = distance(forecast(s[:, 0], f, models), target)
    action = paddle(dev, 'armval', models['push'])['methods']['action']
    for key, value in [('motion', xyz.mean()+.4*deg.mean()), ('spin', spin.mean()),
                       ('push', action['target_mm'])]:
        np.testing.assert_allclose(value, selected[key], atol=.005, err_msg=key)


def audit(root):
    camera_files(root/'training', ['val'])
    camera_files(root/'data', ['test', 'tilt'])
    camera_files(root/'endurance', ['endurance'])
    checkpoints(root)
    for key, result in evaluate(root, root/'data', root/'robot', endurance=root/'endurance').items():
        compare(result, read(root/f'scores/{key}.json'), key)
    print('V15 verified. Three checkpoints, 256 forecasts, 16 camera sequences, '
          '192 paddle strokes, 24 Panda executions and eight 24-second rollouts.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    audit(parser.parse_args().root)
