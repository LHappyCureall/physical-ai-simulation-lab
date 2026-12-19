"""Replay F33 RGB-D bursts and cache matching pre-observation physics forecasts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from coupled_lab.model import rollout
from fidelity_lab import predict
from object_lab.model import free_sensor, identify
from object_lab.observations import observe, schedule
from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest, load_weights, WEIGHTS
from sequence_lab.long_cache import EXPERTS, FROZEN, fingerprints

SPLIT = 'f33five'
RATES = (0, 1, 5)
FRAMES = 240


def sources():
    data = FROZEN/'data'
    recording = _digest(data/f'{SPLIT}.npz')
    camera = _digest(data/f'{SPLIT}_camera.npz')
    atlas = read(data/'atlas.json')
    entry = atlas['files'][f'{SPLIT}_camera.npz']
    if (atlas['smoke'] or atlas['scan_only'] or atlas['worlds'] != list(range(8))
            or entry['sha256'] != camera or entry['source_sha256'] != recording):
        raise ValueError('Invalid image source')
    return dict(raw=recording, rgbd=camera, encoder=_digest(WEIGHTS), **fingerprints())


def segment_groups(updates, hz, length=FRAMES):
    """Intervals are (start, end] at 10 Hz. A burst at end starts the *next* interval."""
    if (hz not in RATES or length % 10 or updates.ndim != 4
            or updates.shape[1:] != (length//2-1, 5, 13)):
        raise ValueError('Incomplete RGB-D interval')
    periods = 10//hz if hz else length
    anchors = np.arange(periods, length, periods)
    valid = np.isfinite(updates[:, anchors//2-1]).all((2, 3))
    groups = {}
    for i, mask in enumerate(valid):
        edges = np.r_[0, anchors[mask], length]
        for start, stop in zip(edges[:-1], edges[1:]):
            groups.setdefault(int(stop-start), []).append((i, int(start)))
    return groups


def segments(initial, force, z, updates, hz):
    for length, rows in segment_groups(updates, hz).items():
        i, start = np.asarray(rows).T
        state = initial[i].astype('d')
        refresh = start > 0
        state[refresh] = updates[i[refresh], start[refresh]//2-1]
        commands = force[i[:, None], start[:, None]*12+np.arange(length*12)]
        target = np.s_[i[:, None], start[:, None]+np.arange(length)]
        yield state, commands, z[i], target


def initial_data():
    with np.load(FROZEN/f'data/{SPLIT}.npz', allow_pickle=False) as raw:
        probe = free_sensor(raw['probe_state'][:8], raw['probe_force'][:8])
        initial, force = raw['state0'][:8], raw['force'][:8]
    return initial, force, identify(probe, load_weights(WEIGHTS), 5)


def build():
    torch.set_num_threads(1)
    source = sources()
    paths, status = {}, {}
    initial, force, z = initial_data()
    layout, ticks, samples, updates = observe(FROZEN/f'data/{SPLIT}_camera.npz', source['raw'], FRAMES*12)
    if not np.array_equal(ticks, schedule(FRAMES*12, 5)):
        raise ValueError('Expected causal 5 Hz bursts')
    poses = int(np.isfinite(samples).all(-1).sum())
    print('Camera poses', poses, '/', samples[..., 0].size, flush=True)
    for name in EXPERTS:
        weights = predict.weights(FROZEN, name)
        for hz in RATES:
            key = f'{name}_{hz}'
            result = np.full((8, FRAMES, 5, 7), np.nan)
            rows = []
            for state, commands, latent, target in segments(initial, force, z, updates, hz):
                x, info = rollout(state, commands, layout, weights, latent,
                                  mode='adaptive', stats=True, device='cpu')
                result[target] = x
                rows.append(dict(length=x.shape[1], segments=len(state), solver=info))
            if not np.isfinite(result).all():
                raise ValueError('Incomplete readout')
            paths[key] = result
            status[key] = rows
            print(key, len(rows), 'segment lengths', flush=True)
    return dict(inputs=source, solver=status, poses=poses, total=samples[..., 0].size,
                layout=[c.tolist() for c in layout], torch=str(torch.__version__)), dict(updates=updates, **paths)


def load(root):
    file = root/'visual.npz'
    meta = read(file.with_suffix('.json'))
    if meta['inputs'] != sources() or meta['sha256'] != _digest(file):
        raise ValueError('Camera or physics archive changed')
    layout = tuple(np.asarray(x) for x in meta['layout'])
    with np.load(file, allow_pickle=False) as archive:
        paths = {k: archive[k] for k in archive.files}
    updates = paths.pop('updates')
    if updates.shape != (8, 119, 5, 13) or len(layout) != 5:
        raise ValueError('Invalid observations')
    for name in EXPERTS:
        for hz in RATES:
            key = f'{name}_{hz}'
            x = paths[key]
            if x.shape != (8, FRAMES, 5, 7) or not np.isfinite(x).all():
                raise ValueError('Invalid compound trajectories')
            np.testing.assert_allclose(np.linalg.norm(x[..., 3:], axis=-1), 1., atol=1.e-6)
            groups = segment_groups(updates, hz)
            if len(groups) != len(meta['solver'][key]):
                raise ValueError('Wrong number of segment lengths')
            for (length, cases), info in zip(groups.items(), meta['solver'][key]):
                if (info['length'] != length or info['segments'] != len(cases)
                        or info['solver']['steps'] != 6*length*len(cases)):
                    raise ValueError('Noncausal reset schedule')
    return layout, updates, paths


def run(root, publish=False):
    file = root/'visual.npz'
    if publish and (file.exists() or file.with_suffix('.json').exists()):
        raise FileExistsError(file)
    meta, paths = build()
    if publish:
        np.savez_compressed(file, **paths)
        save(file.with_suffix('.json'), dict(meta, sha256=_digest(file)))
    _, updates, saved = load(root)
    compare(dict(meta, sha256=_digest(file)), read(file.with_suffix('.json')), 'visual rollouts')
    for k, x in dict(updates=updates, **saved).items():
        np.testing.assert_allclose(paths[k], x, atol=1.e-6, rtol=1.e-6, equal_nan=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    run(args.root, args.publish)
