"""Cross-check the unchanged camera allocation rule on three earlier Isaac Sim archives."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from coupled_lab.model import rollout
from fidelity_lab import predict
from horizon_lab.long_visual_inputs import FRAMES, segments
from object_lab.model import free_sensor, identify
from object_lab.observations import observe, schedule
from object_lab.protocol import SPLITS
from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest, load_weights, WEIGHTS
from sequence_lab.long_cache import EXPERTS, FROZEN, REFERENCE, fingerprints
from .long_schedule import assess

COHORTS = {'i27five': 'coupled', 'a29five': 'adjoint', 's31five': 'shooting'}


def sources(key):
    base = REFERENCE/COHORTS[key]/'data'
    atlas = read(base/'atlas.json')
    video, data = base/f'{key}_camera.npz', base/f'{key}.npz'
    info = atlas['files'][video.name]
    if (atlas['smoke'] or atlas['scan_only'] or atlas['worlds'] != list(range(8))
            or info['sha256'] != _digest(video) or info['source_sha256'] != _digest(data)
            or SPLITS[key][1:3] != (5, 24)):
        raise ValueError('Unexpected camera split')
    return video, data, dict(source=info['source_sha256'], camera=info['sha256'],
                             encoder=_digest(WEIGHTS), seed=SPLITS[key][-1], **fingerprints())


def build(video, sources, inputs):
    layout, ticks, samples, updates = observe(video, sources['source'], FRAMES*12)
    np.testing.assert_array_equal(ticks, schedule(FRAMES*12, 5))
    recovered = int(np.isfinite(samples).all(-1).sum())
    print(video.stem, recovered, 'recovered poses', flush=True)
    physical, solver = {}, {}
    for name in EXPERTS:
        weights = predict.weights(FROZEN, name)
        for hz in (1, 5):
            paths = np.full((8, FRAMES, 5, 7), np.nan)
            records = []
            for state, commands, latent, target in segments(*inputs, updates, hz):
                pred, stats = rollout(state, commands, layout, weights, latent,
                                      mode='adaptive', stats=True, device='cpu')
                paths[target] = pred
                records.append(dict(length=pred.shape[1], segments=len(state), stats=stats))
            if not np.isfinite(paths).all():
                raise ValueError('Missing forecast')
            physical[f'{name}_{hz}'], solver[f'{name}_{hz}'] = paths, records
            print(name, hz, 'Hz', flush=True)
    return dict(inputs=sources, layout=[v.tolist() for v in layout], recovered=recovered,
                expected=int(samples[..., 0].size), solver=solver), dict(updates=updates, **physical)


def run(root, key, publish=False, replay=False):
    torch.set_num_threads(1)
    video, data, hashes = sources(key)
    archive = root/f'{key}.npz'
    target = archive.with_suffix('.json')
    if publish and (archive.exists() or target.exists()):
        raise FileExistsError(archive)
    with np.load(data, allow_pickle=False) as d:
        probe = free_sensor(d['probe_state'][:8], d['probe_force'][:8])
        inputs = d['state0'][:8], d['force'][:8], identify(probe, load_weights(WEIGHTS), 5)
        truth, pair = d['state'][:8, 12::12, :, :7], d['pair'][:8]
    if publish or replay:
        meta, rebuilt = build(video, hashes, inputs)
        if publish:
            np.savez_compressed(archive, **rebuilt)
    if not publish:
        checked = read(target)
        if checked['sha256'] != _digest(archive) or checked['record']['inputs'] != hashes:
            raise ValueError('Camera record changed')
        if replay:
            compare(meta, checked['record'], key)
        meta = checked['record']
    with np.load(archive, allow_pickle=False) as raw:
        paths = {k: raw[k] for k in raw.files}
    if replay:
        for k, v in rebuilt.items():
            np.testing.assert_allclose(paths[k], v, rtol=1.e-6, atol=1.e-6, equal_nan=True)
    layout = tuple(np.asarray(a) for a in meta['layout'])
    result = assess(root, layout, paths.pop('updates'), paths, truth, pair, inputs)
    if publish:
        save(target, dict(sha256=_digest(archive), record=meta, results=result))
    else:
        compare(result, checked['results'], key)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--publish', action='store_true')
    mode.add_argument('--replay', action='store_true')
    parser.add_argument('--key', choices=COHORTS)
    args = parser.parse_args()
    for key in ([args.key] if args.key else COHORTS):
        run(args.root, key, args.publish, args.replay)
