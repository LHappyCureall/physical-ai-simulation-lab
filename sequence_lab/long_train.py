"""Fit long-horizon causal fusion with a matched reset-memory ablation."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from object_lab.score import save
from pose_lab.audit import read
from pose_lab.score import distance
from recursive_lab.pack import _digest
from .long_cache import EXPERTS, fingerprints, training_data
from .long_model import Fusion, cost, features, flatten

SEED = 38024
EPOCHS, BATCH, UNROLL = 8, 64, 24
PERIOD = 120
MODES = ('reset', 'memory')


def examples(a, b, initial, z, force, hz):
    """Integrate applied force over each 100 ms readout bin, in N s."""
    if hz not in (60, 120) or force.shape != (len(a), a.shape[1]*(hz//10), a.shape[2], 3):
        raise ValueError('Expected complete force bins')
    impulse = force.reshape(len(a), a.shape[1], hz//10, a.shape[2], 3).sum(2)/hz
    a, b, p, latent, u = [torch.as_tensor(x, dtype=torch.float32)
                          for x in (a, b, initial[..., :7], z, impulse)]
    return features(a, b, p, latent, u), flatten(a), flatten(b)


def load_cache(cache):
    manifest = read(cache/'metadata.json')
    if manifest['inputs'] != fingerprints() or manifest['hz'] != 10:
        raise ValueError('Unexpected expert weights or data')
    paths = []
    for name in EXPERTS:
        path = cache/f'{name}.npy'
        info = manifest['experts'][name]
        if (info['sha256'] != _digest(path) or info['solver']['ticks'] != 216*4320
                or not 0 <= info['solver']['unconverged'] <= info['solver']['loose'] <= 216*4320):
            raise ValueError('Unverified expert forecast')
        x = np.load(path, allow_pickle=False)
        if x.shape != (216, 720, 4, 7) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError('Invalid long-horizon forecast')
        np.testing.assert_allclose(np.linalg.norm(x[..., 3:], axis=-1), 1., atol=2.e-5)
        paths.append(x)
    data = training_data()
    inputs = examples(*paths, data['state'][:, 0], data['z'], data['force'], 60)
    labels = flatten(torch.from_numpy(data['state'][:, 6::6, :, :7]))
    return (*inputs, labels), manifest


@torch.no_grad()
def validate(net, dev):
    predicted = net(*dev[:-1])[0]
    score = float(cost(predicted, dev[-1]))
    mm, deg = distance(predicted.numpy(), dev[-1].numpy())
    return dict(objective=score, xyz_mm=float(mm.mean()), angle_deg=float(deg.mean()))


def fit(inputs, mode):
    if mode not in MODES:
        raise ValueError(mode)
    torch.manual_seed(SEED)
    net = Fusion(mode == 'memory')
    split = 192*4
    train = [x[:split] for x in inputs]
    dev = [x[split:] for x in inputs]
    if train[0].shape[:2] != (split, 720) or dev[0].shape[:2] != (24*4, 720):
        raise ValueError('Unexpected split size')
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.01)
    log = []
    best, weights = None, None
    step, accumulated = 0, 0.

    def checkpoint():
        nonlocal best, weights, accumulated
        row = dict(step=step, validation=validate(net, dev),
                   train_mean=accumulated/PERIOD if step else None)
        if not np.isfinite(row['validation']['objective']):
            raise ValueError('Nonfinite validation loss')
        log.append(row)
        if best is None or row['validation']['objective'] < best['validation']['objective']:
            best = row
            weights = {key: t.numpy().copy() for key, t in net.state_dict().items()}
        print(mode, step, row['validation'], flush=True)
        accumulated = 0.

    checkpoint()
    for _ in range(EPOCHS):
        for group in torch.randperm(split).split(BATCH):
            carry = None
            for start in range(0, 720, UNROLL):
                x, a, b, y = [t[group, start:start+UNROLL] for t in train]
                opt.zero_grad(set_to_none=True)
                pred, carry = net(x, a, b, carry)
                if carry is not None:
                    carry = carry.detach()
                loss = cost(pred, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                step += 1
                accumulated += float(loss.detach())
                if step % PERIOD == 0:
                    checkpoint()
    row = dict(memory=net.memory, updates=step, selected=best['step'], history=log,
               parameters=sum(x.numel() for x in net.parameters()))
    return weights, row


def train(cache, dest):
    torch.set_num_threads(1)
    dest.mkdir(parents=True, exist_ok=False)
    inputs, manifest = load_cache(cache)
    log = dict(forecasts=manifest, seed=SEED, torch=str(torch.__version__), device='cpu',
               train_worlds=192, val_worlds=24, seconds=72, hz=10, unroll=UNROLL,
               epochs=EPOCHS, batch_bodies=BATCH, validation_period=PERIOD, models={},
               selection='Minimize mean 10 * position error in m + smoothed SO(3) error in rad '
                         'on 24 validation worlds over 72 s, before geometric projection.')
    for mode in MODES:
        weights, row = fit(inputs, mode)
        target = dest/f'{mode}.npz'
        np.savez_compressed(target, **weights)
        log['models'][mode] = dict(**row, sha256=_digest(target))
    save(dest/'training.json', log)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    cli.add_argument('dest', type=Path)
    args = cli.parse_args()
    train(args.cache, args.dest)
