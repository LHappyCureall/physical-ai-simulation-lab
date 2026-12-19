"""Matched temporal ablation, blind pose scoring and checkpoint replay for V39/V40."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from constrained_lab.overlap import measure
from constrained_lab.separate import repair
from fidelity_lab import predict
from implicit_lab.predict import inputs
from object_lab.check import validate
from object_lab.diagnostics import paired
from object_lab.model import CENTER, WIDTH
from object_lab.protocol import SPLITS
from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.score import distance, project
from recursive_lab.pack import _digest
from sequence_lab import long_blind as previous
from sequence_lab.long_cache import EXPERTS, FROZEN, REFERENCE, fingerprints
from sequence_lab.long_score import checkpoints as earlier, readouts
from spatial_lab.score import impacts
from .long_blind import KEY, archive
from .long_model import AngularResidual, angles, preprocess
from .long_train import (BATCH, EPOCHS, MODES, PERIOD, RELATIVE, SEEDS, STEPS, UNROLL,
                         dataset, fit, increments)

OLD = REFERENCE/'sequence/long'
KEYS = (*predict.KEYS, previous.KEY, KEY)


def selection(row):
    history = row['history']
    if [r['step'] for r in history] != list(range(PERIOD, STEPS+1, PERIOD)):
        raise ValueError('Missing validation checkpoint')
    if not np.isfinite([(r['validation_deg'], r['loss']) for r in history]).all():
        raise ValueError('Nonfinite training log')
    if min(history, key=lambda x: x['validation_deg'])['step'] != row['selected']:
        raise ValueError('Unverified checkpoint selection')


def checkpoints(root, run, retrain=None):
    folder = root/run
    log = read(folder/'training.json')
    if (log['cache']['inputs'] != fingerprints() or log['steps'] != STEPS
            or log['validation_period'] != PERIOD or log['relative_weight'] != RELATIVE
            or (log['epochs'], log['batch'], log['unroll']) != (EPOCHS, BATCH, UNROLL)
            or set(log['models']) != set(MODES)):
        raise ValueError('Training protocol mismatch')
    models = {}
    for mode, row in log['models'].items():
        selection(row)
        path = folder/f'{mode}.npz'
        net = AngularResidual(mode == 'graph')
        if (row['seed'] != SEEDS[run] or row['edges'] != net.edges or row['sha256'] != _digest(path)
                or row['params'] != sum(p.numel() for p in net.parameters())):
            raise ValueError('Training checkpoint changed')
        with np.load(path, allow_pickle=False) as d:
            state = {k: torch.from_numpy(d[k]) for k in d.files}
        net.load_state_dict(state)
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise ValueError('Nonfinite checkpoint')
        if retrain is not None:
            data, manifest = retrain
            compare(manifest, log['cache'], 'physics cache')
            weights, details = fit(data, mode, SEEDS[run])
            compare(dict(details, sha256=row['sha256']), row, mode)
            for name, tensor in state.items():
                np.testing.assert_allclose(weights[name], tensor.numpy(), atol=1.e-6, rtol=1.e-5)
        models[mode] = net.eval()
    return models


def experts(root, key):
    worlds, n, seconds, _ = SPLITS[key]
    shape = (worlds, seconds*10, n, 7)
    src = root if key == KEY else OLD if key == previous.KEY else predict.source(FROZEN, key)
    heads, hashes = {}, {}
    for name in EXPERTS:
        if key == KEY:
            x, meta = archive(src, name)
        elif key == previous.KEY:
            path = src/f'predictions/{key}_{name}.npz'
            meta = read(path.with_suffix('.json'))
            if (meta['inputs'] != previous.sources(src) or meta['sha256'] != _digest(path)
                    or meta['method'] != name or meta['hz'] != 10):
                raise ValueError('Invalid V38 archive')
            with np.load(path, allow_pickle=False) as d:
                x = d['poses'].astype('d')
        else:
            x, meta = predict.archived(FROZEN, key, name, shape)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError('Invalid physics forecasts')
        np.testing.assert_allclose(np.linalg.norm(x[..., 3:], axis=-1), 1., atol=2.e-5)
        heads[name], hashes[name] = x, meta['sha256']
    return src, heads, hashes


@torch.no_grad()
def forecast(heads, initial, force, layout, z, memory, models):
    frozen = readouts({'memory': memory}, heads, initial, force, layout, z)
    paths = dict(equal=frozen['equal'], memory=frozen['memory'])
    a, b = (heads[name] for name in EXPERTS)
    world, frames, bodies = a.shape[:3]
    x, mid = preprocess(a, b, initial[..., :7], z, force, 120)
    mass = CENTER[0]+WIDTH[0]*z[..., 0].clip(-1., 1.)
    for run, networks in models.items():
        for mode, net in networks.items():
            q = net(x, mid)[0].numpy().reshape(world, bodies, frames, 4)
            pose = np.concatenate((.5*(a[..., :3]+b[..., :3]), q.transpose(0, 2, 1, 3)), axis=-1)
            paths[f'{run}_{mode}'] = repair(project(pose, layout), layout, mass)
    return paths


def world_metrics(path, truth, events):
    """Weight each world equally. Only complete impact windows are included."""
    mm, deg = distance(path, truth)
    q, y = (torch.tensor(t[..., 3:], dtype=torch.float64) for t in (path, truth))
    changes = torch.rad2deg(angles(increments(q), increments(y))).numpy()
    values = dict(xyz_mm=mm.mean((1, 2)), angle_deg=deg.mean((1, 2)),
                  final_six_deg=deg[:, -60:].mean((1, 2)), increment_deg=changes.mean((1, 2, 3)))
    for number in ('2', '8'):
        if events[number]:
            values[f'impact_{number}_deg'] = np.array([deg[i, t:t+10].mean() for i, t in events[number]])
    return values


def average_seeds(raw, mode):
    keys = list(raw['equal'])
    return {k: np.mean([raw[f'{run}_{mode}'][k] for run in SEEDS], axis=0) for k in keys}


def score(root, key, memory, models):
    src, heads, hashes = experts(root, key)
    state, force, layout, _, z = inputs(src, key)
    paths = forecast(heads, state, force, layout, z, memory, models)
    capture = validate(src/'data', key)
    with np.load(src/f'data/{key}.npz', allow_pickle=False) as data:
        truth = data['state'][:, 12::12, :, :7]
        events = impacts(data['pair'])
    raw, geometry = {}, {}
    for name, path in paths.items():
        raw[name] = world_metrics(path, truth, events)
        geometry[name] = measure(path, layout, stride=1)
    aggregates = {m: average_seeds(raw, m) for m in MODES}
    means = {name: {k: float(x.mean()) for k, x in metrics.items()}
             for name, metrics in {**raw, **aggregates}.items()}
    per_world = {name: {k: x.tolist() for k, x in metrics.items()}
                 for name, metrics in {**raw, **aggregates}.items()}
    difference = {name: {k: paired(values, per_world['graph'][k]) for k, values in per_world[name].items()}
                  for name in ('equal', 'memory', 'local')}
    for name in ('equal', 'memory', 'local', 'graph'):
        print(key, name, {k: round(x, 3) for k, x in means[name].items()}, flush=True)
    return dict(source=capture['sha256'], archives=hashes, worlds=len(truth), bodies=len(layout),
                seconds=truth.shape[1]//10, seed=SPLITS[key][-1],
                impact_windows={k: events[k] for k in ('2', '8')}, means=means, by_world=per_world,
                baseline_minus_graph=difference, overlap=geometry)


def audit(root, publish=False, retrain=None):
    torch.set_num_threads(1)
    target = root/'scores.json'
    if publish and target.exists():
        raise FileExistsError(target)
    replay = dataset(retrain) if retrain else None
    models = {run: checkpoints(root, run, replay) for run in SEEDS}
    memory = earlier(OLD)['memory']
    digests = {run: _digest(root/run/'training.json') for run in SEEDS}
    scores = dict(training=digests, memory_sha256=_digest(OLD/'memory.npz'), seeds=SEEDS,
                  aggregation='Average errors across three training seeds before paired world bootstrap. '
                              'Baseline minus graph. 10000 resamples, seed 18117, 95% percentile interval.',
                  test={key: score(root, key, memory, models) for key in KEYS})
    if publish:
        save(target, scores)
    else:
        compare(scores, read(target), 'angular residuals')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--retrain', type=Path, help='Regenerate all fits from this physics cache')
    args = parser.parse_args()
    audit(args.root, args.publish, args.retrain)
