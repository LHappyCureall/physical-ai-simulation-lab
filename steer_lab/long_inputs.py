"""Independent 18 s camera archives for V44, replayed with frozen physics."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from coupled_lab.model import rollout
from fidelity_lab import predict
from horizon_lab.long_visual_inputs import segment_groups
from object_lab.model import free_sensor, identify
from object_lab.observations import observe, schedule
from object_lab.protocol import SPLITS
from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest, load_weights, WEIGHTS
from sequence_lab.long_cache import EXPERTS, FROZEN, REFERENCE, fingerprints

TEST = {'i25five': 'implicit', 'r23five': 'recursive', 's21five': 'spatial'}


def source(key):
    src = REFERENCE/TEST[key]/'data'
    atlas = read(src/'atlas.json')
    camera, data = src/f'{key}_camera.npz', src/f'{key}.npz'
    row = atlas['files'][camera.name]
    if (atlas['smoke'] or atlas['scan_only'] or atlas['worlds'] != list(range(8))
            or row['sha256'] != _digest(camera) or row['source_sha256'] != _digest(data)
            or SPLITS[key][1:3] != (5, 18)):
        raise ValueError('Changed V44 holdout')
    return camera, data, dict(source=row['source_sha256'], camera=row['sha256'],
                              encoder=_digest(WEIGHTS), seed=SPLITS[key][-1], **fingerprints())


def initial_data(data):
    with np.load(data, allow_pickle=False) as d:
        probe = free_sensor(d['probe_state'][:8], d['probe_force'][:8])
        latent = identify(probe, load_weights(WEIGHTS), 5)
        return (d['state0'][:8], d['force'][:8], latent)


def intervals(inputs, updates, hz):
    """Each segment receives only its own first state and the known control schedule."""
    initial, force, latent = inputs
    for length, rows in segment_groups(updates, hz, force.shape[1]//12).items():
        i, t = np.asarray(rows).T
        s = initial[i].astype('d')
        valid = t > 0
        s[valid] = updates[i[valid], t[valid]//2-1]
        command = force[i[:, None], 12*t[:, None]+np.arange(12*length)]
        yield s, command, latent[i], np.s_[i[:, None], t[:, None]+np.arange(length)]


def build(key, camera, data, hashes):
    inputs = initial_data(data)
    ticks = inputs[1].shape[1]
    layout, t, samples, updates = observe(camera, hashes['source'], ticks)
    np.testing.assert_array_equal(t, schedule(ticks, 5))
    found = int(np.isfinite(samples).all(-1).sum())
    print(key, 'RGB-D poses', found, flush=True)
    physical, stats = {}, {}
    for name in EXPERTS:
        weights = predict.weights(FROZEN, name)
        for hz in (1, 5):
            path = np.full((8, ticks//12, 5, 7), np.nan)
            rows = []
            for state, force, latent, where in intervals(inputs, updates, hz):
                pred, info = rollout(state, force, layout, weights, latent,
                                     mode='adaptive', stats=True, device='cpu')
                path[where] = pred
                rows.append(dict(length=pred.shape[1], segments=len(state), stats=info))
            if not np.isfinite(path).all():
                raise ValueError('Incomplete physics path')
            physical[f'{name}_{hz}'], stats[f'{name}_{hz}'] = path, rows
            print(key, name, hz, 'Hz ready', flush=True)
    meta = dict(inputs=hashes, layout=[x.tolist() for x in layout], recovered=found,
                expected=int(samples[..., 0].size), solver=stats)
    return meta, dict(updates=updates, **physical)


def read_archive(root, key, hashes):
    path = root/f'{key}.npz'
    info = read(path.with_suffix('.json'))
    if _digest(path) != info['sha256'] or info['record']['inputs'] != hashes:
        raise ValueError('Invalid prediction archive')
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    frames = SPLITS[key][2]*10
    updates = arrays['updates']
    if updates.shape != (8, frames//2-1, 5, 13):
        raise ValueError('Changed camera coverage')
    for hz in (1, 5):
        groups = segment_groups(updates, hz, frames)
        for name in EXPERTS:
            label = f'{name}_{hz}'
            track = arrays[label]
            logs = info['record']['solver'][label]
            if (track.shape != (8, frames, 5, 7) or not np.isfinite(track).all()
                    or len(logs) != len(groups)):
                raise ValueError('Changed expert coverage')
            np.testing.assert_allclose(np.linalg.norm(track[..., 3:], axis=-1), 1., atol=1.e-6)
            for (length, rows), log in zip(groups.items(), logs):
                if (log['length'] != length or log['segments'] != len(rows)
                        or log['stats']['steps'] != length*len(rows)*6):
                    raise ValueError('Changed physical reset boundaries')
    return info['record'], arrays


def run(root, key, publish):
    root.mkdir(exist_ok=True, parents=True)
    dest = root/f'{key}.npz'
    if publish and (dest.exists() or dest.with_suffix('.json').exists()):
        raise FileExistsError(dest)
    camera, data, hashes = source(key)
    record, physical = build(key, camera, data, hashes)
    if publish:
        np.savez_compressed(dest, **physical)
        save(dest.with_suffix('.json'), dict(sha256=_digest(dest), record=record))
    stored, archive = read_archive(root, key, hashes)
    compare(record, stored, key)
    for name, path in physical.items():
        np.testing.assert_allclose(path, archive[name], atol=1.e-6, rtol=1.e-6, equal_nan=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--key', choices=TEST)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    for key in ([args.key] if args.key else TEST):
        run(args.root, key, args.publish)
