"""Causal V41 angular correction with a matched uniform replay control."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

from horizon_lab.long_model import (angles, conjugate, exponential, logarithm, norm,
                                    preprocess, product)
from horizon_lab.long_score import OLD
from horizon_lab.long_train import increments
from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest, load
from sequence_lab.long_cache import EXPERTS, SOURCE, fingerprints
from sequence_lab.long_score import checkpoints as base_models
from sequence_lab.long_train import examples, load_cache

SEEDS = (42031, 42032, 42033)
MODES = ('uniform', 'hard')
TRACKS = 192*4
BATCH, WINDOW, EPOCHS, EXTRA, PERIOD = 64, 24, 8, 90, 150
STEPS = (TRACKS//BATCH*(720//WINDOW)+EXTRA)*EPOCHS
WIDTH, FEATURES = 24, 44


@torch.no_grad()
def observations(a, b, initial, z, force, hz, memory):
    """Combine frozen memory and swept proxies. Training labels never enter here."""
    x, mid = preprocess(a, b, initial[..., :7], z, force, hz)
    pose = memory(*examples(a, b, initial, z, force, hz))[0]
    q = pose[..., 3:]
    # Log(mid^-1 B) has magnitude half the experts' separation, at most pi/2.
    spread = norm(x[..., 9:12])
    age = torch.arange(1, x.shape[1]+1, dtype=x.dtype)[None, :, None]/10.
    gain = (spread/.7).clamp_max(1.)*(age/(age+1.))
    innovation = logarithm(product(conjugate(mid), q))
    return torch.cat((x, innovation), -1), pose, gain


class Correction(nn.Module):
    """Bounded right increment about the frozen V38 rotation in body coordinates."""
    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(FEATURES, WIDTH, batch_first=True)
        self.head = nn.Linear(WIDTH, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, pose, gain, hidden=None):
        out, hidden = self.cell(x, hidden)
        update = self.head(out)
        tangent = .6*gain*update/(1.+update.square().sum(-1, keepdim=True)).sqrt()
        return normalize(product(pose[..., 3:], exponential(tangent)), dim=-1), hidden


def repeated_windows(pair):
    """At 60 Hz, mark 10 output bins from each *repeated* scene impact onset."""
    if pair.ndim != 2 or pair.shape[1] % 6:
        raise ValueError('Expected 60 Hz pair flags and complete 10 Hz bins')
    mask = np.zeros((len(pair), pair.shape[1]//6), bool)
    for i, row in enumerate(pair):
        ticks = np.flatnonzero(row)
        # Discard the first contact. Start another episode after 6 quiet ticks.
        starts = ticks[1:][np.diff(ticks) > 6]//6
        for t in starts:
            if t+10 <= mask.shape[1]:
                mask[i, t:t+10] = True
    return torch.from_numpy(mask).repeat_interleave(4, dim=0)


@torch.no_grad()
def priority(pose, truth, impacts):
    """Prioritize high V38 error in post-impact training blocks."""
    err = torch.rad2deg(angles(pose[..., 3:], truth)).squeeze(-1)
    if impacts.shape != err.shape or err.shape[1] % WINDOW:
        raise ValueError('Event mask must cover all complete replay windows')
    score = (impacts*err).reshape(-1, WINDOW).sum(1)
    n = impacts.reshape(-1, WINDOW).sum(1)
    # Rank by mean impacted error, downweighting windows with <5 impacted samples.
    eligible = torch.where(n > 0)[0]
    if not len(eligible):
        raise ValueError('No repeated impacts in replay')
    severity = score/n.clamp_min(5)
    keep = max(1, len(eligible)//4)
    ids = eligible[severity[eligible].argsort(descending=True, stable=True)[:keep]]
    return ids, dict(eligible=len(eligible), retained=keep, total=len(n),
                     cutoff_deg=float(severity[ids[-1]]), mean_priority_deg=float(severity[ids].mean()))


def dataset(cache):
    # Reuse the verified V38 cache, including shape, force and disjoint split checks.
    (_, a, b, labels), manifest = load_cache(cache)
    data = [load(SOURCE, key) for key in ('i27train', 'i27val')]
    initial, z, force, pair = [np.concatenate([d[key] for d in data])
                                for key in ('state', 'z', 'force', 'pair')]
    def unpack(x):
        return x.reshape(216, 4, 720, 7).transpose(1, 2).numpy()
    inputs = observations(unpack(a), unpack(b), initial[:, 0], z, force, 60, base_models(OLD)['memory'])
    truth = normalize(labels[..., 3:], dim=-1)
    masks = repeated_windows(pair)
    cases, info = priority(inputs[1][:TRACKS], truth[:TRACKS], masks[:TRACKS])
    train, val = zip(*(v.split([TRACKS, 24*4]) for v in (*inputs, truth)))
    return train, (*val, masks[TRACKS:]), cases, info, manifest


def errors(pred, truth):
    return angles(pred, truth).squeeze(-1), angles(increments(pred), increments(truth))


@torch.no_grad()
def validation(model, data):
    x, base, gain, truth, events = data
    absolute, relative = errors(model(x, base, gain)[0], truth)
    mean, impact, change = [float(torch.rad2deg(y).mean()) for y in
                            (absolute, absolute[events], relative)]
    return dict(deg=mean, repeated_deg=impact, change_deg=change,
                objective=.75*mean+.25*impact+.5*change)


def fit(data, seed, mode):
    train, val, hard = data[:3]
    if mode not in MODES or seed not in SEEDS:
        raise ValueError('Unexpected replay run')
    torch.manual_seed(seed)
    net = Correction()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    info = dict(mode=mode, seed=seed, initial=validation(net, val), history=[])
    best = weights = None
    step, loss_sum = 0, 0.

    def update(batch, carry):
        nonlocal step, loss_sum, best, weights
        opt.zero_grad(set_to_none=True)
        q, carry = net(*batch[:-1], carry)
        absolute, change = errors(q, batch[-1])
        loss = absolute.mean()+.5*change.mean()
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
            if step % (PERIOD*3) == 0:
                print(seed, mode, step, 'validation deg', metrics['deg'], flush=True)
        return carry.detach()

    blocks = 720//WINDOW
    pool = hard if mode == 'hard' else torch.arange(TRACKS*blocks)
    for epoch in range(EPOCHS):
        for tracks in torch.randperm(TRACKS).split(BATCH):
            carry = None
            for t in range(0, 720, WINDOW):
                carry = update([v[tracks, t:t+WINDOW] for v in train], carry)
        # Extra draws have the same budget for both methods. Reconstruct one
        # previous block of causal context without scoring or learning from it.
        rng = torch.Generator().manual_seed(seed+100*epoch)
        draws = pool[torch.randint(len(pool), (EXTRA, BATCH), generator=rng)]
        for ids in draws:
            i = (ids//blocks)[:, None]
            t = (ids%blocks)[:, None]*WINDOW+torch.arange(WINDOW)
            with torch.no_grad():
                carry = net.cell(train[0][i, (t-WINDOW).clamp_min(0)])[1]
                carry[:, t[:, 0] == 0] = 0.
            update([v[i, t] for v in train], carry)
    if step != STEPS or best is None:
        raise ValueError('Incomplete fit')
    return weights, info


def protocol():
    return dict(seeds=list(SEEDS), batch=BATCH, epochs=EPOCHS, window=WINDOW, extra=EXTRA,
                steps=STEPS, validation_period=PERIOD, tracks=TRACKS, hz=10, seconds=72,
                parameters=sum(p.numel() for p in Correction().parameters()),
                base_sha256=_digest(OLD/'memory.npz'), inputs=fingerprints())


def checkpoints(root, data=None):
    meta = read(root/'training.json')
    compare(meta['protocol'], protocol(), 'V41 protocol')
    if data is not None:
        compare(meta['cache'], data[-1], 'physics cache')
        compare(meta['priority'], data[-2], 'hard replay')
    models = {}
    for seed in SEEDS:
        for mode in MODES:
            label = f'{mode}_{seed}'
            row = meta['models'][label]
            path = root/f'{label}.npz'
            history = row['history']
            if (row['seed'] != seed or row['mode'] != mode or _digest(path) != row['sha256']
                    or [v['step'] for v in history] != list(range(PERIOD, STEPS+1, PERIOD))
                    or min(history, key=lambda v: v['objective'])['step'] != row['selected']):
                raise ValueError('Invalid replay checkpoint or selection')
            net = Correction()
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
    if (root/'training.json').exists() or any(root.glob('*_42*.npz')):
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
