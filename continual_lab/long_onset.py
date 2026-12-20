"""Exploratory V50 onset classifier. Its outputs never enter the main forecast."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from implicit_lab.predict import inputs
from object_lab.diagnostics import paired
from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest, load
from sequence_lab.long_cache import EXPERTS, SOURCE, fingerprints
from .long_blind import KEY
from .long_diagnostic import command_key, onsets, starts
from .long_events import clock, measure
from .long_score import HISTORY, source, verify_splits
from .long_train import TRAIN, assigned_ticks

SEEDS = (50131, 50132, 50133)
MODES = ('commands', 'physics')
BATCH, EPOCHS = 4096, 8
WIDTH, N_COMMAND = 24, 23
N_PHYSICAL = N_COMMAND+2+2*8


def motion(initial, path):
    """Sweep the predicted center segments within each 100 ms interval."""
    n = path.shape[2]
    end = path[..., :3].astype('f')
    start = np.concatenate([initial[:, None, :, :3].astype('f'), end[:, :-1]], 1)
    move = end-start
    rel = start[..., :, None, :]-start[..., None, :, :]
    step = move[..., :, None, :]-move[..., None, :, :]
    tau = np.clip(-(rel*step).sum(-1)/np.maximum((step*step).sum(-1), 1.e-9), 0., 1.)
    distance = np.linalg.norm(rel+tau[..., None]*step, axis=-1)
    distance[..., np.arange(n), np.arange(n)] = np.inf
    closest = np.take_along_axis(tau, distance.argmin(-1, keepdims=True), axis=-1)[..., 0]
    return np.stack((np.linalg.norm(move[..., :2], axis=-1)/.1, move[..., 2]/.1,
                     (end[..., 2]-.1)/.1, np.max(abs(end[..., :2]), axis=-1)/.38,
                     distance.min(-1)/.1, (distance < .10).sum(-1), (distance < .16).sum(-1),
                     closest), -1).clip(-5., 5.).astype('f')


def features(initial, command, z, heads, hz):
    """Only reset, probe, current/past commands and frozen expert paths enter here."""
    key = command_key(command, hz)
    w, ticks, n = key.shape
    pulse = command.reshape(w, ticks, hz//10, n, 3).sum(2)/hz
    strength = np.stack((np.linalg.norm(pulse[..., :2], axis=-1)/.15, pulse[..., 2]/.2), -1)
    acc = np.pad(strength.astype('d'), ((0, 0), (9, 0), (0, 0), (0, 0))).cumsum(1)
    recent = acc[:, 9:]-acc[:, :-9]
    phase = np.eye(19, dtype='f')[clock(ticks)]
    fields = [np.broadcast_to(phase[None, :, None], (*key.shape, 19)), (key[..., None] >= 19),
              (strength[..., :1] > 0.), recent, np.broadcast_to(z[:, None, :, :2], (*key.shape, 2))]
    x = np.concatenate(fields+[motion(initial, heads[k]) for k in EXPERTS], -1).astype('f')
    if x.shape[-1] != N_PHYSICAL or not np.isfinite(x).all():
        raise ValueError('Invalid onset features')
    return torch.from_numpy(x), key


def network():
    return nn.Sequential(nn.Linear(N_PHYSICAL, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH),
                         nn.SiLU(), nn.Linear(WIDTH, 1))


def mask(x, mode):
    if mode == 'physics':
        return x
    if mode != 'commands':
        raise ValueError('Unknown onset ablation')
    out = x.clone()
    out[..., N_COMMAND:] = 0.
    return out


def preparation(cache, root):
    records = read(root/'training.json')['data']['cache']
    compare(read(cache/'metadata.json'), records, 'frozen physics metadata')
    compare(fingerprints(), records['inputs'], 'frozen physics inputs')
    paths = {}
    for k in EXPERTS:
        file = cache/f'{k}.npy'
        compare(_digest(file), records['experts'][k]['sha256'], 'frozen physics path')
        paths[k] = np.load(file, allow_pickle=False)
    groups = []
    for key, part in zip(TRAIN, (slice(0, 192), slice(192, 216))):
        d = load(SOURCE, key)
        y = starts(assigned_ticks(d['pair'], d['state']), 6)
        x, command = features(d['state'][:, 0], d['force'], d['z'], {k: v[part] for k, v in paths.items()}, 60)
        if command.shape != y.shape or not (y.sum((1, 2)) > 0).all():
            raise ValueError('Incomplete onset supervision')
        groups.append((x, y, command))
    return groups


def train(groups, seed, mode):
    (x, y, _), (valid, labels, _) = groups
    x = mask(x.flatten(0, 2), mode)
    valid = mask(valid, mode)
    truth = torch.from_numpy(y.ravel()).float()
    torch.manual_seed(seed)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    history, best, state = [], None, None
    for epoch in range(1, EPOCHS+1):
        loss_sum = 0.
        for idx in torch.randperm(len(x)).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = bce(net(x[idx]).squeeze(-1), truth[idx])
            loss.backward()
            opt.step()
            loss_sum += len(idx)*float(loss.detach())
        with torch.no_grad():
            p = net(valid).squeeze(-1).sigmoid().numpy()
            result = measure(labels, p)
            row = dict(epoch=epoch, loss=loss_sum/len(x),
                       ap=float(np.mean(result['average_precision'])), brier=float(np.mean(result['brier'])))
            history.append(row)
            if best is None or row['ap'] > best['ap']:
                best = row
                state = {k: v.numpy().copy() for k, v in net.state_dict().items()}
    print(seed, mode, best, flush=True)
    return state, dict(selected=best['epoch'], history=history)


def fits(cache, root):
    groups = preparation(cache, root)
    _, y, key = groups[0]
    hits = np.bincount(key.ravel(), weights=y.ravel(), minlength=38)
    counts = np.bincount(key.ravel(), minlength=38)
    model, info = {}, {}
    for seed in SEEDS:
        for mode in MODES:
            name = f'{mode}_{seed}'
            state, info[name] = train(groups, seed, mode)
            model.update({name+'_'+k: v for k, v in state.items()})
    stats = dict(positive=[int(d[1].sum()) for d in groups], size=[d[1].size for d in groups],
                 frequency=float(y.mean()), rate=((hits+1.)/(counts+2.)).tolist(),
                 models=info, cache=_digest(cache/'metadata.json'), steps_per_fit=EPOCHS*(y.size//BATCH))
    return model, stats


@torch.no_grad()
def predict(x, model):
    result = {}
    for mode in MODES:
        values = []
        f = mask(x, mode)
        for seed in SEEDS:
            net = network()
            net.load_state_dict({k: torch.from_numpy(model[f'{mode}_{seed}_{k}']) for k in net.state_dict()})
            values.append(net(f).squeeze(-1).sigmoid().numpy())
        result[mode] = np.mean(values, 0)
    return result


def cohort(key, root, model, stats, primary):
    src, heads, _ = source(root, key)
    file = src/f'data/{key}.npz'
    compare(_digest(file), primary['source'], 'primary source')
    state, command, _, _, z = inputs(src, key)
    x, k = features(state, command, z, heads, 120)
    forecasts = predict(x, model)
    forecasts['clock_recent'] = np.asarray(stats['rate'])[k]
    forecasts['constant'] = np.full(k.shape, stats['frequency'])
    with np.load(file, allow_pickle=False) as data:
        labels = onsets(data['pair'])
    rows = {}
    for name, first in (('all', 0), ('after_one', 10)):
        y = labels[:, first:]
        rows[name] = dict(positive=int(y.sum()), size=y.size, per_world={
            method: measure(y, p[:, first:]) for method, p in forecasts.items()})
    return rows


def summary(rows):
    results = {}
    for part in ('all', 'after_one'):
        d = [r[part]['per_world'] for r in rows]
        values = {k: {m: np.concatenate([item[k][m] for item in d]) for m in d[0][k]} for k in d[0]}
        means = {k: {m: float(v.mean()) for m, v in group.items()} for k, group in values.items()}
        gain = {k: paired(values['physics']['average_precision'], values[k]['average_precision'])
                for k in ('clock_recent', 'commands')}
        results[part] = dict(means=means, physics_ap_gain=gain)
    return results


def run(root, cache=None, publish=False):
    torch.set_num_threads(1)
    verify_splits()
    weights = root/'onset.npz'
    dest = root/'onset.json'
    if publish and (weights.exists() or dest.exists() or cache is None):
        raise ValueError('Supply the training cache and a study without onset results')
    if cache is not None:
        fresh, info = fits(cache, root)
    if publish:
        np.savez_compressed(weights, **fresh)
    else:
        record = read(dest)
        compare(_digest(weights), record['sha256'], 'onset weights')
        if cache is not None:
            compare(info, record['training'], 'onset refit')
        info = record['training']
    with np.load(weights, allow_pickle=False) as archive:
        models = {k: archive[k] for k in archive.files}
    if cache is not None:
        for name, value in fresh.items():
            np.testing.assert_allclose(value, models[name], atol=1.e-6, rtol=1.e-5)
    scores = read(root/'scores.json')
    records = {k: cohort(k, root, models, info, scores['cohorts'][k]) for k in (KEY, *HISTORY)}
    primary = summary([records[KEY]])
    history = summary([records[k] for k in HISTORY])
    print('New worlds', primary, flush=True)
    print('Historical replay', history, flush=True)
    out = dict(exploratory=True, primary=primary, history=history, cohorts=records,
               scores=_digest(root/'scores.json'), sha256=_digest(weights), training=info)
    if publish:
        save(dest, out)
    else:
        compare(out, record, 'exploratory onset study')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--cache', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    run(args.root, args.cache, args.publish)
