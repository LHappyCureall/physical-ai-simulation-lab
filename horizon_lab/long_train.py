"""Fit causal angular residuals over V31 and V33 physics trajectories."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from object_lab.score import save
from pose_lab.audit import read
from recursive_lab.pack import _digest
from sequence_lab.long_cache import EXPERTS, fingerprints, training_data
from sequence_lab.long_model import flatten
from .long_model import AngularResidual, angles, conjugate, preprocess, product

EPOCHS, BATCH, UNROLL, PERIOD = 8, 64, 24, 120
SEEDS = {'model': 40038, 'replica1': 40039, 'replica2': 40040}
MODES = ('local', 'graph')
RELATIVE = .1
STEPS = EPOCHS*(192*4//BATCH)*(720//UNROLL)


def dataset(cache):
    manifest = read(cache/'metadata.json')
    if manifest['inputs'] != fingerprints() or manifest['hz'] != 10:
        raise ValueError('Unexpected expert or source data')
    paths = []
    for name in EXPERTS:
        source = cache/f'{name}.npy'
        stats = manifest['experts'][name]
        if stats['sha256'] != _digest(source) or stats['solver']['ticks'] != 216*4320:
            raise ValueError('Unverified physics cache')
        x = np.load(source, allow_pickle=False)
        if x.shape != (216, 720, 4, 7) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError('Invalid trajectory')
        np.testing.assert_allclose(np.linalg.norm(x[..., 3:], axis=-1), 1., atol=2.e-5)
        paths.append(x)
    data = training_data()
    state = data['state']
    x, mid = preprocess(*paths, state[:, 0, :, :7], data['z'], data['force'], 60)
    truth = torch.nn.functional.normalize(flatten(torch.from_numpy(state[:, 6::6, :, 3:7])), dim=-1)
    return (x, mid, truth), manifest


def increments(q):
    return product(q[:, 1:], conjugate(q[:, :-1]))


def objective(predicted, truth):
    absolute = angles(predicted, truth)
    relative = angles(increments(predicted), increments(truth))
    return absolute.mean()+RELATIVE*relative.mean()


@torch.no_grad()
def validate(net, data):
    pred = net(*data[:-1])[0]
    return float(torch.rad2deg(angles(pred, data[-1])).mean())


def fit(dataset, mode, seed):
    if mode not in MODES:
        raise ValueError('Expected local or graph')
    train, dev = zip(*(x.split([192*4, 24*4]) for x in dataset))
    torch.manual_seed(seed)
    model = AngularResidual(edges=mode == 'graph')
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    log = dict(seed=seed, edges=model.edges, baseline_deg=validate(model, dev), history=[],
               params=sum(p.numel() for p in model.parameters()))
    best = None
    step, accumulated = 0, 0.
    for _ in range(EPOCHS):
        for tracks in torch.randperm(len(train[0])).split(BATCH):
            hidden = None
            for t in range(0, 720, UNROLL):
                x, mid, truth = [v[tracks, t:t+UNROLL] for v in train]
                opt.zero_grad(set_to_none=True)
                pred, hidden = model(x, mid, hidden)
                hidden = hidden.detach()
                loss = objective(pred, truth)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                step += 1
                accumulated += float(loss.detach())
                if step % PERIOD:
                    continue
                deg = validate(model, dev)
                if not np.isfinite(deg):
                    raise ValueError('Invalid validation')
                log['history'].append(dict(step=step, loss=accumulated/PERIOD, validation_deg=deg))
                accumulated = 0.
                if best is None or deg < best:
                    best = deg
                    log['selected'] = step
                    weights = {k: v.numpy().copy() for k, v in model.state_dict().items()}
                print(mode, step, 'validation degrees', deg, flush=True)
    if step != STEPS:
        raise ValueError('Incomplete training streams')
    return weights, log


def train(cache, root, run):
    torch.set_num_threads(1)
    dest = root/run
    dest.mkdir(parents=True, exist_ok=False)
    data, manifest = dataset(cache)
    log = dict(cache=manifest, device='cpu', torch=str(torch.__version__), worlds=192,
               validation_worlds=24, seconds=72, hz=10, epochs=EPOCHS, batch=BATCH, unroll=UNROLL,
               relative_weight=RELATIVE, steps=STEPS, validation_period=PERIOD, models={},
               selection='Lowest mean smoothed SO(3) degrees over all validation frames among trained checkpoints')
    for mode in MODES:
        weights, result = fit(data, mode, SEEDS[run])
        path = dest/f'{mode}.npz'
        np.savez_compressed(path, **weights)
        log['models'][mode] = dict(**result, sha256=_digest(path))
    save(dest/'training.json', log)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--run', choices=SEEDS)
    args = parser.parse_args()
    for run in ([args.run] if args.run else SEEDS):
        train(args.cache, args.root, run)
