"""V45 gated arc interpolation with causally predicted inputs and failure reweighting."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

from horizon_lab.long_model import exponential, product
from horizon_lab.long_score import OLD
from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest, load
from refine_lab.long_train import (BATCH, FEATURES, TRACKS, WIDTH, WINDOW,
                                   dataset as frozen, errors)
from sequence_lab.long_cache import SOURCE, fingerprints

SEEDS = (46031, 46032, 46033)
MODES = ('plain', 'weighted')
EPOCHS, PERIOD = 8, 360
STEPS = TRACKS//BATCH*(720//WINDOW)*EPOCHS


class Router(nn.Module):
    """Route along the shortest inter-expert arc using a bounded recurrent gate."""
    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(FEATURES, WIDTH, batch_first=True)
        self.head = nn.Linear(WIDTH, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, pose, gain, hidden=None):
        out, hidden = self.cell(x, hidden)
        # x[-3:] and x[9:12] share an axis in the expert midpoint frame.
        # Their exponentials commute. Interpolate the old and proposed tangents.
        target = self.head(out).tanh()*x[..., 9:12]
        step = gain*(target-x[..., -3:])
        return normalize(product(pose[..., 3:], exponential(step)), dim=-1), hidden


def repeat_proxy(pair, state):
    """60 Hz shards only have scene flags. Assign each flagged tick to its closest pair."""
    if (pair.ndim != 2 or pair.shape[1] % 6 or state.ndim != 4
            or state.shape[:2] != (len(pair), pair.shape[1]+1)
            or state.shape[2] < 2 or state.shape[3] < 3):
        raise ValueError('Expected 60 Hz scene flags and poses including reset')
    worlds, ticks = pair.shape
    n = state.shape[2]
    mask = np.zeros((worlds, n, ticks//6), bool)
    i, j = np.triu_indices(n, k=1)
    for w, row in enumerate(pair):
        t = np.flatnonzero(row)
        p = state[w, t+1, :, :3]
        nearest = np.square(p[:, i]-p[:, j]).sum(-1).argmin(-1)
        for b in range(n):
            times = t[(i[nearest] == b) | (j[nearest] == b)]
            for k in times[1:][np.diff(times) > 6]//6:
                if k+10 <= ticks//6:
                    mask[w, b, k:k+10] = True
    return torch.from_numpy(mask.reshape(-1, ticks//6))


def dataset(cache):
    train, val, _, _, manifest = frozen(cache)
    masks = []
    for key in ('i27train', 'i27val'):
        d = load(SOURCE, key)
        masks.append(repeat_proxy(d['pair'], d['state']))
    ang, inc = errors(train[1][..., 3:], train[-1])
    # Frozen baseline failure severity, with equal maximum contributions from
    # absolute and incremental error. Training weights never enter the router.
    severity = (ang/np.pi).clamp_max(1.) + torch.nn.functional.pad(
        (inc.squeeze(-1)/.35).clamp_max(1.), (1, 0))
    weights = 1.+2.*masks[0]*severity
    stats = dict(train_frames=int(masks[0].sum()), validation_frames=int(masks[1].sum()),
                 mean_weight=float(weights.mean()), peak_weight=float(weights.max()))
    if min(stats['train_frames'], stats['validation_frames']) <= 0:
        raise ValueError('Missing repeated contact supervision')
    return (*train, weights), (*val[:-1], masks[1]), stats, manifest


@torch.no_grad()
def validation(model, data):
    x, base, gain, truth, events = data
    absolute, relative = errors(model(x, base, gain)[0], truth)
    mean, impact, change = [float(torch.rad2deg(y).mean()) for y in
                            (absolute, absolute[events], relative)]
    return dict(deg=mean, repeated_deg=impact, change_deg=change,
                objective=.5*mean+.5*impact+change)


def fit(data, seed, mode):
    train, val = data[:2]
    if mode not in MODES or seed not in SEEDS:
        raise ValueError('Unexpected replay run')
    torch.manual_seed(seed)
    net = Router()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    info = dict(mode=mode, seed=seed, initial=validation(net, val), history=[])
    best = weights = None
    step, loss_sum = 0, 0.

    def update(batch, carry):
        nonlocal step, loss_sum, best, weights
        opt.zero_grad(set_to_none=True)
        q, carry = net(*batch[:3], carry)
        absolute, change = errors(q, batch[3])
        w = batch[4] if mode == 'weighted' else torch.ones_like(batch[4])
        loss = (absolute*w).sum()/w.sum() + (change.squeeze(-1)*w[:, 1:]).sum()/w[:, 1:].sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        step += 1
        loss_sum += float(loss.detach())
        if step % PERIOD == 0:
            metrics = validation(net, val)
            info['history'].append(dict(step=step, loss=loss_sum/PERIOD, **metrics))
            loss_sum = 0.
            if best is None or metrics['objective'] < best:
                weights = {k: v.numpy().copy() for k, v in net.state_dict().items()}
                best = metrics['objective']
                info['selected'] = step
            print(seed, mode, step, metrics, flush=True)
        return carry.detach()

    for _ in range(EPOCHS):
        for tracks in torch.randperm(TRACKS).split(BATCH):
            carry = None
            for t in range(0, 720, WINDOW):
                carry = update([v[tracks, t:t+WINDOW] for v in train], carry)
    if step != STEPS or best is None:
        raise ValueError('Incomplete fit')
    return weights, info


def protocol():
    return dict(seeds=list(SEEDS), batch=BATCH, epochs=EPOCHS, window=WINDOW, loss_increment=1.,
                steps=STEPS, validation_period=PERIOD, tracks=TRACKS, hz=10, seconds=72,
                parameters=sum(p.numel() for p in Router().parameters()),
                base_sha256=_digest(OLD/'memory.npz'), inputs=fingerprints())


def checkpoints(root, data=None):
    meta = read(root/'training.json')
    compare(meta['protocol'], protocol(), 'V45 protocol')
    expected = {f'{mode}_{seed}' for seed in SEEDS for mode in MODES}
    if set(meta['models']) != expected or meta['cache']['inputs'] != fingerprints():
        raise ValueError('Unexpected fit set or frozen forecasts')
    if data is not None:
        compare(meta['cache'], data[-1], 'physics cache')
        compare(meta['priority'], data[-2], 'failure weights')
    models = {}
    for seed in SEEDS:
        for mode in MODES:
            label = f'{mode}_{seed}'
            row = meta['models'][label]
            path = root/f'{label}.npz'
            history = row['history']
            if (row['seed'] != seed or row['mode'] != mode or _digest(path) != row['sha256']
                    or [v['step'] for v in history] != list(range(PERIOD, STEPS+1, PERIOD))
                    or not np.isfinite([v for entry in history for v in entry.values()]).all()
                    or min(history, key=lambda v: v['objective'])['step'] != row['selected']):
                raise ValueError('Invalid replay checkpoint or selection')
            net = Router()
            with np.load(path, allow_pickle=False) as d:
                state = {k: torch.from_numpy(d[k]) for k in d.files}
            net.load_state_dict(state)
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise ValueError('Nonfinite model weights')
            if data is not None:
                fresh, log = fit(data, seed, mode)
                compare(dict(**log, sha256=row['sha256']), row, label)
                for k, value in state.items():
                    np.testing.assert_allclose(fresh[k], value.numpy(), atol=1.e-6, rtol=1.e-5)
            models[label] = net.eval()
    return models


def train(cache, root):
    torch.set_num_threads(1)
    root.mkdir(exist_ok=True, parents=True)
    if (root/'training.json').exists() or any(root.glob('*_46*.npz')):
        raise FileExistsError('Use a fresh training directory')
    data = dataset(cache)
    log = dict(protocol=protocol(), torch=str(torch.__version__), device='cpu', cache=data[-1],
               priority=data[-2], models={})
    for seed in SEEDS:
        for mode in MODES:
            weights, info = fit(data, seed, mode)
            path = root/f'{mode}_{seed}.npz'
            np.savez_compressed(path, **weights)
            log['models'][path.stem] = dict(**info, sha256=_digest(path))
    save(root/'training.json', log)
    checkpoints(root)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    train(args.cache, args.root)
