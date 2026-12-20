"""V50 joint contact classification and recurrent rotation correction for free bodies."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits, normalize

from horizon_lab.long_model import conjugate, exponential, local, logarithm, product
from object_lab.protocol import POOL, SPLITS, TEST
from object_lab.score import save
from passage_lab import long_filter as filt
from passage_lab import long_train as v46
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest, load
from return_lab import long_train as v48
from sequence_lab.long_cache import SOURCE, fingerprints

SEEDS = (50031, 50032, 50033)
MODES = ('event', 'unsupervised_gate')
TRAIN = ('i27train', 'i27val')
BATCH, BLOCK, EPOCHS = 128, 24, 6
PERIOD = v46.TRACKS//BATCH*(720//BLOCK)
STEPS = EPOCHS*PERIOD
FEATURES, WIDTH = 63, 24
CLASS_WEIGHT = 1.
PRIOR = v48.PRIOR


def assigned_ticks(flags, state):
    """Infer the participants of each 60 Hz scene contact for training only."""
    if (flags.ndim != 2 or flags.shape[1] % 6 or state.ndim != 4 or state.shape[2] < 2
            or state.shape[3] < 3 or state.shape[:2] != (len(flags), flags.shape[1]+1)):
        raise ValueError('Bad training contact dimensions')
    w, t = flags.shape
    n = state.shape[2]
    hit = np.zeros((w, t, n), bool)
    i, j = np.triu_indices(n, k=1)
    for s, row in enumerate(flags):
        ticks = np.flatnonzero(row)
        centers = state[s, ticks+1, :, :3]
        ids = np.square(centers[:, i]-centers[:, j]).sum(-1).argmin(-1)
        hit[s, ticks, i[ids]] = True
        hit[s, ticks, j[ids]] = True
    if not np.array_equal(hit.any(-1), flags):
        raise ValueError('Lost a training scene event')
    return hit


def weak_contacts(flags, state):
    ticks = assigned_ticks(flags, state)
    w, t, n = ticks.shape
    hit = ticks.reshape(w, t//6, 6, n).any(2).transpose(0, 2, 1)
    return torch.from_numpy(hit.reshape(w*n, -1)).float()


@torch.no_grad()
def encode(x, base, gain, prior, retention):
    """The anchor advances normally through the first second and then stays fixed."""
    raw = prior(x[..., :44], base, gain)[0]
    q = filt.filter_pose(raw, x, gain, retention)
    t = x.shape[1]
    index = torch.arange(t).clamp_max(9)
    anchor = q[:, index]
    delta = logarithm(product(conjugate(anchor), q))
    gravity = torch.zeros_like(delta)
    gravity[..., 2] = 1.
    age = ((torch.arange(t, dtype=x.dtype)+1.)/10.).clamp_max(1.)
    warm = age[None, :, None].expand_as(gain)
    return torch.cat((x, local(anchor, gravity), delta, warm), -1), anchor


class EventRotation(nn.Module):
    """A shared GRU interpolates quiet and impact corrections on a rotation tangent."""
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(FEATURES, WIDTH, batch_first=True)
        self.contact = nn.Linear(WIDTH, 1)
        self.rotation = nn.Linear(WIDTH, 6)
        nn.init.constant_(self.contact.bias, -2.5)
        nn.init.zeros_(self.rotation.weight)
        nn.init.zeros_(self.rotation.bias)

    def forward(self, features, anchor, hidden=None, *, fixed_gate=None):
        h, hidden = self.gru(features, hidden)
        logits = self.contact(h)
        probability = logits.sigmoid() if fixed_gate is None else torch.full_like(logits, fixed_gate)
        quiet, impact = self.rotation(h).chunk(2, -1)
        update = torch.lerp(quiet, impact, probability)
        tangent = features[..., -1:]*update/(1.+update.square().sum(-1, keepdim=True)).sqrt()
        q = normalize(product(anchor, exponential(tangent)), dim=-1)
        return q, logits[..., 0], hidden


def dataset(cache):
    """Read only the two V27 development splits and frozen predicted features."""
    train, val, manifest = v48.dataset(cache)
    checked = []
    for key in TRAIN:
        group = load(SOURCE, key)
        ids = np.unique(group['ids']).tolist()
        if set(ids).intersection(TEST) or (key == TRAIN[0] and not set(ids) <= set(POOL)):
            raise ValueError('Unexpected held-out shapes in development')
        labels = weak_contacts(group['pair'], group['state'])
        checked.append((labels, dict(split=key, seed=SPLITS[key][-1], ids=ids,
                                     body_bins=labels.numel(), positive=int(labels.sum()))))
    if set(checked[0][1]['ids']).intersection(checked[1][1]['ids']):
        raise ValueError('Overlapping development geometries')
    return (*train[:5], checked[0][0]), (*val[:5], checked[1][0]), dict(
        cache=manifest, groups=[c[1] for c in checked])


def prepared(data, seed):
    prior_seed = v46.SEEDS[SEEDS.index(seed)]
    prior = v46.checkpoints(PRIOR)[f'weighted_{prior_seed}']
    retention = filt.verify(PRIOR)
    return tuple((*encode(*group[:3], prior, retention), *group[3:]) for group in data[:2])


@torch.no_grad()
def validation(net, dev):
    x, anchor, truth, repeated, contact = dev
    q, logits, _ = net(x, anchor)
    angle, change = v46.errors(q, truth)
    all_deg, repeat, inc = [float(torch.rad2deg(v).mean()) for v in (angle, angle[repeated], change)]
    return dict(deg=all_deg, repeat_deg=repeat, increment_deg=inc,
                brier=float((logits.sigmoid()-contact).square().mean()),
                objective=.5*all_deg+.5*repeat+.25*inc)


def fit(groups, seed, mode):
    if seed not in SEEDS or mode not in MODES:
        raise ValueError('Unknown fit')
    train, dev = groups
    torch.manual_seed(seed)
    model = EventRotation()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    history = []
    best = state = None
    step = 0
    for _ in range(EPOCHS):
        total = 0.
        for ids in torch.randperm(v46.TRACKS).split(BATCH):
            hidden = None
            for t in range(0, 720, BLOCK):
                inputs, anchor, truth, weight, labels = [v[ids, t:t+BLOCK] for v in train]
                opt.zero_grad(set_to_none=True)
                q, logits, hidden = model(inputs, anchor, hidden)
                hidden = hidden.detach()
                absolute, relative = v46.errors(q, truth)
                loss = (weight*absolute).sum()/weight.sum()
                loss = loss+.25*(weight[:, 1:]*relative.squeeze(-1)).sum()/weight[:, 1:].sum()
                if mode == 'event':
                    loss = loss+CLASS_WEIGHT*binary_cross_entropy_with_logits(logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                total += float(loss.detach())
                step += 1
        row = dict(step=step, loss=total/PERIOD, **validation(model, dev))
        history.append(row)
        if best is None or row['objective'] < best['objective']:
            best = row
            state = {k: v.numpy().copy() for k, v in model.state_dict().items()}
        print(seed, mode, row, flush=True)
    return state, dict(seed=seed, mode=mode, history=history, selected=best['step'])


def protocol():
    return dict(seeds=list(SEEDS), anchors=list(v46.SEEDS), modes=list(MODES), epochs=EPOCHS,
                batch=BATCH, block=BLOCK, steps=STEPS, period=PERIOD, coefficient=CLASS_WEIGHT,
                parameters=sum(p.numel() for p in EventRotation().parameters()), inputs=fingerprints(),
                prior=_digest(PRIOR/'training.json'), filter_sha256=_digest(PRIOR/'filter.json'))


def checkpoints(root, replay=None):
    info = read(root/'training.json')
    compare(protocol(), info['protocol'], 'V50 training protocol')
    compare(info['data']['cache']['inputs'], fingerprints(), 'physics cache')
    if replay is not None:
        compare(info['data'], replay[-1], 'V50 data')
    models = {}
    for seed in SEEDS:
        data = prepared(replay, seed) if replay is not None else None
        for mode in MODES:
            label = f'{mode}_{seed}'
            item = info['models'][label]
            file = root/f'{label}.npz'
            rows = item['history']
            if (item['seed'] != seed or item['mode'] != mode or item['sha256'] != _digest(file)
                    or [r['step'] for r in rows] != list(range(PERIOD, STEPS+1, PERIOD))
                    or not np.isfinite([v for r in rows for v in r.values()]).all()
                    or min(rows, key=lambda r: r['objective'])['step'] != item['selected']):
                raise ValueError('Changed angular checkpoint')
            model = EventRotation()
            with np.load(file, allow_pickle=False) as d:
                weights = {k: torch.from_numpy(d[k]) for k in d.files}
            model.load_state_dict(weights)
            if not all(torch.isfinite(v).all() for v in model.parameters()):
                raise ValueError('Nonfinite angular model')
            if data is not None:
                fresh, log = fit(data, seed, mode)
                compare(dict(**log, sha256=item['sha256']), item, label)
                for k, value in weights.items():
                    np.testing.assert_allclose(fresh[k], value.numpy(), atol=1.e-6, rtol=1.e-5)
            models[label] = model.eval()
    return models


def train(cache, root):
    torch.set_num_threads(1)
    root.mkdir(parents=True, exist_ok=True)
    if (root/'training.json').exists() or any(root.glob('*_50*.npz')):
        raise FileExistsError(root)
    data = dataset(cache)
    report = dict(protocol=protocol(), data=data[-1], device='cpu', torch=str(torch.__version__), models={})
    for seed in SEEDS:
        groups = prepared(data, seed)
        for mode in MODES:
            state, log = fit(groups, seed, mode)
            file = root/f'{mode}_{seed}.npz'
            np.savez_compressed(file, **state)
            report['models'][file.stem] = dict(**log, sha256=_digest(file))
    save(root/'training.json', report)
    checkpoints(root)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    train(args.cache, args.root)
