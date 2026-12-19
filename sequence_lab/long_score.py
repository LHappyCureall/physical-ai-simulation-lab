"""Replay the V37–38 long-horizon experiment and check validation-only selection."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from constrained_lab.overlap import measure
from constrained_lab.separate import repair
from fidelity_lab import predict
from fidelity_lab.score import equal_readout
from implicit_lab.predict import inputs
from object_lab.check import validate
from object_lab.diagnostics import paired
from object_lab.model import CENTER, WIDTH
from object_lab.protocol import SPLITS
from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.score import distance, project, window
from recursive_lab.pack import _digest
from .long_cache import EXPERTS, FROZEN, fingerprints
from .long_model import Fusion
from .long_train import BATCH, EPOCHS, MODES, PERIOD, SEED, UNROLL, examples, fit, load_cache

FIELDS = ('xyz_mm', 'angle_deg')


def chosen(row):
    expected = EPOCHS*(192*4//BATCH)*(720//UNROLL)
    steps = [s['step'] for s in row['history']]
    if row['updates'] != expected or steps != list(range(0, expected+1, PERIOD)):
        raise ValueError('Incomplete training log')
    if not np.isfinite([s['validation']['objective'] for s in row['history']]).all():
        raise ValueError('Nonfinite validation score')
    best = min(row['history'], key=lambda x: x['validation']['objective'])
    if row['selected'] != best['step']:
        raise ValueError('Checkpoint selection does not match validation')
    return best


def checkpoints(dest, cache=None):
    log = read(dest/'training.json')
    if (log['forecasts']['inputs'] != fingerprints() or log['seed'] != SEED
            or [log[k] for k in ('epochs', 'unroll', 'batch_bodies', 'validation_period')]
            != [EPOCHS, UNROLL, BATCH, PERIOD] or set(log['models']) != set(MODES)):
        raise ValueError('Invalid training metadata')
    if cache is not None:
        data, manifest = load_cache(cache)
        compare(manifest, log['forecasts'], 'cached forecasts')
    models = {}
    for mode, row in log['models'].items():
        path = dest/f'{mode}.npz'
        net = Fusion(mode == 'memory')
        chosen(row)
        if row['memory'] != net.memory or row['sha256'] != _digest(path):
            raise ValueError('Trained weights do not match log')
        with np.load(path, allow_pickle=False) as archive:
            state = {k: torch.from_numpy(archive[k]) for k in archive.files}
        net.load_state_dict(state)
        if not all(torch.isfinite(x).all() for x in net.parameters()):
            raise ValueError('Invalid checkpoint')
        if cache is not None:
            fresh, history = fit(data, mode)
            compare(dict(history, sha256=row['sha256']), row, mode)
            for name, weight in state.items():
                np.testing.assert_allclose(fresh[name], weight.numpy(), atol=1.e-6, rtol=1.e-5)
        models[mode] = net.eval()
    return models


@torch.no_grad()
def estimate(net, x, shape):
    pred = net(*x)[0].numpy().reshape(shape[0], shape[2], shape[1], 7)
    return pred.transpose(0, 2, 1, 3).astype('d')


def blind(key, models):
    """Expert archive hashes include the source and corresponding frozen weights."""
    world, n, seconds, _ = SPLITS[key]
    src = predict.source(FROZEN, key)
    initial, force, layout, _, z = inputs(src, key)
    shape = (world, seconds*10, n, 7)
    heads, provenance = {}, {}
    for name in EXPERTS:
        heads[name], entry = predict.archived(FROZEN, key, name, shape)
        provenance[name] = entry['sha256']
    return readouts(models, heads, initial, force, layout, z), layout, provenance


def readouts(models, heads, initial, force, layout, z):
    shape = heads['full'].shape
    paths = dict(full=heads['full'], equal=equal_readout(heads, layout, z))
    x = examples(*[heads[k] for k in EXPERTS], initial, z, force, 120)
    mass = CENTER[0]+WIDTH[0]*z[..., 0].clip(-1., 1.)
    for mode, net in models.items():
        pose = estimate(net, x, shape)
        paths[mode] = repair(project(pose, layout), layout, mass)
    return paths


def metrics(path, truth, layout, repeated):
    if not np.isfinite(path).all() or path.shape != truth.shape:
        raise ValueError('Unexpected readout')
    np.testing.assert_allclose(np.linalg.norm(path[..., 3:], axis=-1), 1., atol=2.e-5)
    w, t = repeated
    result = dict(overlap=measure(path, layout, stride=1))
    for key, values in zip(FIELDS, distance(path, truth)):
        post = values[w[:, None], t[:, None]+np.arange(10)]
        result[key] = dict(mean=float(values.mean()), per_world=values.mean((1, 2)).tolist(),
                           last_six_s=float(values[:, -60:].mean()),
                           second_impact_1s=float(post.mean()) if len(post) else None,
                           six_second_bins=values.mean((0, 2)).reshape(-1, 60).mean(1).tolist())
    return result


def score(key, models):
    paths, layout, provenance = blind(key, models)
    src = predict.source(FROZEN, key)/'data'
    return summarize(src, key, paths, layout, provenance)


def summarize(src, key, paths, layout, provenance):
    report = validate(src, key)
    with np.load(src/f'{key}.npz', allow_pickle=False) as data:
        truth = data['state'][:, 12::12, :, :7]
        repeated = window(data['pair'], True)
    rows = {}
    for name, path in paths.items():
        rows[name] = metrics(path, truth, layout, repeated)
        print(key, name, *(round(rows[name][k]['mean'], 4) for k in FIELDS), flush=True)
    effects = {name: {unit: paired(row[unit]['per_world'], rows['memory'][unit]['per_world'])
                      for unit in FIELDS} for name, row in rows.items() if name != 'memory'}
    return dict(source=report['sha256'], archives=provenance, worlds=len(truth), bodies=len(layout),
                seconds=truth.shape[1]//10, second_impact_worlds=len(repeated[0]),
                methods=rows, gains_vs_memory=effects)


def audit(dest, publish=False, cache=None):
    torch.set_num_threads(1)
    target = dest/'scores.json'
    if publish and target.exists():
        raise FileExistsError(target)
    models = checkpoints(dest, cache)
    scores = dict(training_sha256=_digest(dest/'training.json'),
                  bootstrap='Baseline minus memory, 10000 paired world resamples, seed 18117, 95% percentile CI',
                  test={key: score(key, models) for key in predict.KEYS})
    if publish:
        save(target, scores)
    else:
        compare(scores, read(target), 'long-horizon scores')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('dest', type=Path)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--retrain', type=Path, help='Check both fits again using this local forecast cache')
    args = cli.parse_args()
    audit(args.dest, args.publish, args.retrain)
