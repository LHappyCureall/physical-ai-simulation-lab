"""V47 rotation memory with a differentiable secant spin-momentum objective."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import avg_pool1d, normalize, pad

from horizon_lab.long_model import conjugate, exponential, logarithm, product
from object_lab.score import save
from passage_lab.long_train import TRACKS, WINDOW, dataset as previous, errors
from pose_lab.audit import compare, read
from recursive_lab.engine import material
from recursive_lab.pack import _digest
from sequence_lab.long_cache import REFERENCE, fingerprints, training_data
from unified_lab.shapes import catalog, offsets

PRIOR = REFERENCE/'passage/long'
SEEDS = (48031, 48032, 48033)
MODES = ('momentum', 'kinematic')
BATCH, EPOCHS = 128, 6
PERIOD = TRACKS//BATCH*(720//WINDOW)
STEPS = EPOCHS*PERIOD
SCALE = .001
LAMBDA = .25
TRACE = 10
WIDTH = 24


def inertia(ids, z):
    """One compound tensor per track, estimated from shape and the probe code."""
    tiles = [offsets(x) for x in catalog()]
    coords = np.stack([np.pad(v, ((0, 7-len(v)), (0, 0))) for v in tiles])
    valid = np.arange(7) < np.array([len(v) for v in tiles])[:, None]
    if ids.shape != z.shape[:2] or ids.ndim != 2 or ids.min() < 0 or ids.max() >= len(tiles):
        raise ValueError('Invalid layout or probe code')
    return material(torch.tensor(coords[ids], dtype=torch.float64), torch.tensor(valid[ids]),
                    torch.as_tensor(z, dtype=torch.float64))[-2].flatten(0, 1)


def momentum(q, tensor):
    """World-frame angular momentum in N m s, principal secant over 100 ms."""
    start = q[:, :-1]
    rotation = logarithm(product(conjugate(start), q[:, 1:]))
    halfway = product(start, exponential(.5*rotation))
    body = (10.*rotation)@tensor.transpose(-1, -2)
    axis = halfway[..., :3]
    tmp = 2.*torch.linalg.cross(axis, body)
    return body+halfway[..., 3:]*tmp+torch.linalg.cross(axis, tmp)


def augment(x, first, second, initial, tensor):
    """Add two instantaneous momenta and their causal one-second running means."""
    reset = torch.as_tensor(initial[..., 3:7], dtype=x.dtype).reshape(-1, 1, 4)
    def trace(path):
        q = torch.as_tensor(path[..., 3:7], dtype=x.dtype).transpose(1, 2).flatten(0, 1)
        series = normalize(torch.cat((reset, q), 1), dim=-1)
        return momentum(series, tensor)/SCALE
    current = torch.cat((trace(first), trace(second)), -1)
    history = avg_pool1d(pad(current.transpose(1, 2), (TRACE-1, 0)), TRACE, stride=1)
    return torch.cat((x, current.clamp(-4., 4.), history.transpose(1, 2).clamp(-4., 4.)), -1)


class SpinMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(56, WIDTH, batch_first=True)
        self.head = nn.Linear(WIDTH, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, base, gain, state=None, *, reset=False):
        if reset:
            # Break both temporal paths added by V47. The baseline keeps its own history.
            v = torch.cat((x[..., :50], torch.zeros_like(x[..., 50:])), -1)
            y = self.gru(v.reshape(-1, 1, v.shape[-1]))[0].reshape(*x.shape[:2], WIDTH)
            state = None
        else:
            y, state = self.gru(x, state)
        target = self.head(y).tanh()*x[..., 9:12]
        step = gain*(target-x[..., 41:44])
        return normalize(product(base[..., 3:], exponential(step)), dim=-1), state


def dataset(cache):
    train, dev, _, manifest = previous(cache)
    source = training_data()
    tensor = inertia(source['ids'], source['z']).float()
    paths = [np.load(cache/f'{name}.npy', allow_pickle=False) for name in ('v31', 'full')]
    x = augment(torch.cat((train[0], dev[0])), *paths, source['state'][:, 0], tensor)
    outputs = []
    for group, sl in ((train, slice(None, TRACKS)), (dev, slice(TRACKS, None))):
        _, base, gain, truth, mask = group
        target = momentum(truth, tensor[sl])
        outputs.append((x[sl], base, gain, truth, mask, tensor[sl], target))
    return *outputs, manifest


@torch.no_grad()
def validation(model, dev):
    x, base, gain, truth, repeated, tensor, target = dev
    q = model(x, base, gain)[0]
    angle, inc = errors(q, truth)
    a, r, d = [float(torch.rad2deg(v).mean()) for v in (angle, angle[repeated], inc)]
    spin = float((momentum(q, tensor)-target).norm(dim=-1).mean()/SCALE)
    return dict(angle_deg=a, repeat_deg=r, increment_deg=d, momentum_mNms=spin,
                objective=.5*a+.5*r+d+np.rad2deg(LAMBDA*spin))


def fit(data, seed, mode):
    train, dev, _ = data
    if seed not in SEEDS or mode not in MODES:
        raise ValueError('Unexpected fit')
    torch.manual_seed(seed)
    model = SpinMemory()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    history = []
    best = state = None
    step = 0
    for _ in range(EPOCHS):
        total = 0.
        for i in torch.randperm(TRACKS).split(BATCH):
            hidden = None
            for t in range(0, 720, WINDOW):
                opt.zero_grad(set_to_none=True)
                x, base, gain, truth, weights = [v[i, t:t+WINDOW] for v in train[:5]]
                q, hidden = model(x, base, gain, hidden)
                hidden = hidden.detach()
                angle, inc = errors(q, truth)
                delta = inc.squeeze(-1)
                if mode == 'momentum':
                    error = momentum(q, train[5][i])-train[6][i, t:t+WINDOW-1]
                    delta = delta+LAMBDA*error.norm(dim=-1)/SCALE
                loss = (angle*weights).sum()/weights.sum()
                loss = loss+(delta*weights[:, 1:]).sum()/weights[:, 1:].sum()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                step += 1
                total += float(loss.detach())
        row = dict(step=step, loss=total/PERIOD, **validation(model, dev))
        history.append(row)
        if best is None or row['objective'] < best['objective']:
            best = row
            state = {k: v.numpy().copy() for k, v in model.state_dict().items()}
        print(seed, mode, row, flush=True)
    return state, dict(mode=mode, seed=seed, history=history, selected=best['step'])


def protocol():
    return dict(seeds=list(SEEDS), modes=list(MODES), batch=BATCH, epochs=EPOCHS,
                window=WINDOW, trace=TRACE, steps=STEPS, period=PERIOD, scale=SCALE,
                coefficient=LAMBDA, inputs=fingerprints(), parameters=sum(
                    p.numel() for p in SpinMemory().parameters()))


def checkpoints(root, replay=None):
    meta = read(root/'training.json')
    compare(protocol(), meta['protocol'], 'V47 training protocol')
    compare(meta['cache']['inputs'], fingerprints(), 'V47 source archive')
    if replay is not None:
        compare(meta['cache'], replay[-1], 'V47 fit inputs')
    models = {}
    for seed in SEEDS:
        for mode in MODES:
            label = f'{mode}_{seed}'
            path = root/f'{label}.npz'
            info = meta['models'][label]
            rows = info['history']
            if (info['seed'] != seed or info['mode'] != mode or info['sha256'] != _digest(path)
                    or [r['step'] for r in rows] != list(range(PERIOD, STEPS+1, PERIOD))
                    or not np.isfinite([v for r in rows for v in r.values()]).all()
                    or min(rows, key=lambda r: r['objective'])['step'] != info['selected']):
                raise ValueError('Invalid angular checkpoint')
            model = SpinMemory()
            with np.load(path, allow_pickle=False) as d:
                weights = {k: torch.from_numpy(d[k]) for k in d.files}
            model.load_state_dict(weights)
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError('Nonfinite checkpoint')
            if replay is not None:
                state, log = fit(replay, seed, mode)
                compare(dict(**log, sha256=info['sha256']), info, label)
                for k, value in weights.items():
                    np.testing.assert_allclose(state[k], value.numpy(), atol=1.e-6, rtol=1.e-5)
            models[label] = model.eval()
    return models


def train(cache, root):
    torch.set_num_threads(1)
    root.mkdir(parents=True, exist_ok=True)
    if (root/'training.json').exists() or any(root.glob('*_48*.npz')):
        raise FileExistsError(root)
    data = dataset(cache)
    log = dict(cache=data[-1], protocol=protocol(), torch=str(torch.__version__), models={})
    for seed in SEEDS:
        for mode in MODES:
            state, info = fit(data, seed, mode)
            path = root/f'{mode}_{seed}.npz'
            np.savez_compressed(path, **state)
            log['models'][path.stem] = dict(**info, sha256=_digest(path))
    save(root/'training.json', log)
    checkpoints(root)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    train(args.cache, args.root)
