"""V50 free-body evaluation with frozen anchors, new test worlds and matched controls."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from implicit_lab.predict import inputs
from object_lab.diagnostics import paired
from object_lab.protocol import DEV, POOL, SPLITS, TEST
from object_lab.score import save
from passage_lab import long_score as v46
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest
from refine_lab import long_score as v42
from return_lab import long_score as v48
from return_lab.long_train import REFERENCE, augment, inertia
from . import long_events
from .long_blind import KEY, archive
from .long_train import PRIOR, SEEDS, TRAIN, checkpoints, dataset, encode

OLD = REFERENCE/'return/long'
HISTORY = (v48.KEY, *v48.HISTORY)
METHODS = ('hold', 'after_one', 'v46', 'v48', 'unsupervised_gate', 'fixed_gate', 'event')


def verify_splits():
    keys = (KEY, *HISTORY, *TRAIN)
    if (SPLITS[KEY] != (8, 8, 84, 50408) or [k for k, v in SPLITS.items() if v[-1] == 50408] != [KEY]
            or len({SPLITS[k][-1] for k in keys}) != len(keys) or set(TEST).intersection(DEV+POOL)):
        raise ValueError('Test population overlaps the development protocol')


def models(root, replay=None):
    return (v42.base_models(v42.OLD)['memory'], v46.checkpoints(PRIOR), v48.checkpoints(OLD),
            checkpoints(root, replay), v48.verify(OLD))


def source(root, key):
    if key in (KEY, v48.KEY, v46.KEY, v42.KEY):
        src, fn = {KEY: (root, archive), v48.KEY: (OLD, v48.archive),
                   v46.KEY: (PRIOR, v46.archive), v42.KEY: (v46.REFINE, v42.archive)}[key]
        heads, hashes = fn(src)
        return src, heads, hashes
    if key not in HISTORY:
        raise ValueError('Unexpected scoring cohort')
    return v42.experts(v42.HORIZON, key)


@torch.no_grad()
def forecast(heads, initial, force, z, tensor, nets, rate):
    """Input-only forecast. No later sensor states or collision labels enter here."""
    memory, prior, previous, models_by_seed, calibration = nets
    a, b = heads['v31'], heads['full']
    w, t, n = a.shape[:3]
    x, base, gain = v42.observations(a, b, initial, z, force, 120, memory)
    spin = augment(x, a, b, initial, tensor.float())
    estimates = {}
    for i, seed in enumerate(SEEDS):
        prior_head = prior[f'weighted_{v46.SEEDS[i]}']
        features, anchor = encode(spin, base, gain, prior_head, calibration[1])
        older = prior_head(x, base, gain)[0]
        old = previous[f'momentum_{v48.SEEDS[i]}'](spin, base, gain)[0]
        net = models_by_seed[f'event_{seed}']
        full, logits, _ = net(features, anchor)
        ablated = models_by_seed[f'unsupervised_gate_{seed}'](features, anchor)[0]
        fixed = net(features, anchor, fixed_gate=rate)[0]
        estimates[seed] = dict(after_one=anchor, v46=v48.stabilize(older, spin, gain, 0., calibration[1]),
                               v48=v48.stabilize(old, spin, gain, *calibration),
                               unsupervised_gate=ablated, fixed_gate=fixed, event=full,
                               probability=logits.sigmoid().numpy().reshape(w, n, t).transpose(0, 2, 1))
    return estimates


def effects(rows):
    return {k: {m: paired(v, rows['event'][m]) for m, v in rows[k].items()} for k in METHODS[:-1]}


def evaluate(root, key, nets, control):
    src, heads, hashes = source(root, key)
    initial, force, _, _, z = inputs(src, key)
    path = src/f'data/{key}.npz'
    with np.load(path, allow_pickle=False) as d:
        ids = d['ids']
        if not np.all(ids == np.asarray(TEST)):
            raise ValueError('Unexpected scoring shapes')
        tensor = inertia(ids, z)
        estimates = forecast(heads, initial, force, z, tensor, nets, control['frequency'])
        truth = torch.tensor(d['state'][:, 12::12, :, 3:7], dtype=torch.float64)
        pair = d['pair']
    repeated = v42.repeated_bodies(pair)
    measure, rapid = v48.metrics(truth, repeated, tensor)
    rows = dict(hold=measure(torch.tensor(initial[..., 3:7]).reshape(-1, 1, 4).expand(-1, truth.shape[1], -1)))
    probs = {}
    for seed, predictions in estimates.items():
        probs[f'event_{seed}'] = predictions.pop('probability')
        for name, q in predictions.items():
            rows[f'{name}_{seed}'] = measure(q)
    probs['event'] = np.mean(list(probs.values()), axis=0)
    contacts = long_events.evaluate(pair, probs, control)
    for name in METHODS[1:]:
        rows[name] = {k: np.mean([rows[f'{name}_{s}'][k] for s in SEEDS], axis=0)
                      for k in rows['hold']}
    if key != KEY:
        old = read(OLD/'scores.json')['cohorts'][key]
        compare(_digest(path), old['source'], 'V48 source')
        for k in ('hold', 'after_one', 'v46', 'v48'):
            for m, v in rows[k].items():
                compare(v.tolist(), old['per_world']['full' if k == 'v48' else k][m], key+' '+k+' '+m)
    means = {k: {m: float(v.mean()) for m, v in row.items()} for k, row in rows.items()}
    for k in ('after_one', 'v48', 'event'):
        print(key, k, {m: round(v, 4) for m, v in means[k].items()}, flush=True)
    print(key, 'event detection', contacts['all']['means']['event'], flush=True)
    return dict(seed=SPLITS[key][-1], source=_digest(path), experts=hashes, worlds=len(initial),
                repeat_frames=repeated.sum((1, 2)).tolist(), rapid_frames=rapid,
                per_world={k: {m: v.tolist() for m, v in row.items()} for k, row in rows.items()},
                means=means, baseline_minus_event=effects(rows), contacts=contacts)


def historical(results):
    rows = {method: {k: np.concatenate([results[s]['per_world'][method][k] for s in HISTORY])
                     for k in results[HISTORY[0]]['means'][method]} for method in METHODS}
    contacts = {}
    for region in ('all', 'after_one'):
        controls = {}
        for method in ('constant', 'cycle', 'event'):
            records = [results[s]['contacts'][region]['per_world'][method] for s in HISTORY]
            controls[method] = {k: float(np.mean(np.concatenate([d[k] for d in records]))) for k in records[0]}
        contacts[region] = controls
    return dict(worlds=sum(results[s]['worlds'] for s in HISTORY),
                means={k: {m: float(v.mean()) for m, v in row.items()} for k, row in rows.items()},
                baseline_minus_event=effects(rows), contacts=contacts)


def audit(root, publish=False, retrain=None):
    torch.set_num_threads(1)
    target = root/'scores.json'
    if publish and target.exists():
        raise FileExistsError(target)
    verify_splits()
    nets = models(root, dataset(retrain) if retrain else None)
    control = long_events.controls()
    groups = {key: evaluate(root, key, nets, control) for key in (KEY, *HISTORY)}
    result = dict(training=_digest(root/'training.json'), previous=_digest(OLD/'scores.json'),
                  primary=KEY, historical=list(HISTORY), cohorts=groups, history=historical(groups),
                  event_baselines=control, bootstrap_draws=10000, bootstrap_seed=18117)
    if publish:
        save(target, result)
    else:
        compare(result, read(target), 'V50 rotation and event study')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--retrain', type=Path)
    args = cli.parse_args()
    audit(args.root, args.publish, args.retrain)
