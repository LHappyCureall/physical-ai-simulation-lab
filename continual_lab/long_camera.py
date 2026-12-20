"""V50 fixed-clock RGB-D replay with one common acquisition schedule."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from horizon_lab.long_model import conjugate, logarithm, product
from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest
from refine_lab import long_score as v42
from refine_lab.long_schedule import counts
from sequence_lab.long_cache import REFERENCE
from steer_lab.long_inputs import TEST, initial_data, intervals, read_archive, source
from return_lab.long_score import pack
from return_lab.long_train import inertia
from .long_events import labels, measure
from .long_score import OLD, forecast, models
from .long_train import PRIOR, SEEDS

METHODS = ('v46', 'v48', 'event', 'unsupervised_gate')
RATES = ('one_hz', 'adaptive', 'five_hz')


@torch.no_grad()
def cohort(key, old, nets, previous, frequency):
    _, data, hashes = source(key)
    folder = REFERENCE/'steer/long'
    _, cached = read_archive(folder, key, hashes)
    if old['source'] != _digest(data) or old['archive'] != _digest(folder/f'{key}.npz'):
        raise ValueError('V46 camera archive changed')
    updates = cached['updates']
    allocation = old['policies']['value']
    mask = np.asarray(allocation['selected_fast'], dtype=bool)
    compare(counts(mask, updates), allocation['schedule'], 'frozen burst schedule')
    valid = np.c_[np.ones(8, bool), np.isfinite(updates[:, 4::5]).all((2, 3))]
    if (np.diff(mask, axis=1) & ~valid[:, 1:]).any():
        raise ValueError('Switching on a missed boundary')
    sensors = initial_data(data)
    with np.load(data, allow_pickle=False) as d:
        ids = d['ids'][:8]
        truth = d['state'][:8, 12::12, :, 3:7]
        observed = d['pair'][:8]
        repeated = v42.repeated_bodies(observed)
        contacts = labels(observed)
    rates = []
    for hz in (1, 5):
        errors = {k: np.full(repeated.shape, np.nan) for k in (*METHODS, 'probability')}
        visits = np.zeros(repeated.shape[:2], int)
        for state, force, z, where in intervals(sensors, updates, hz):
            tensor = inertia(ids[where[0][:, 0]], z)
            heads = {k: cached[f'{k}_{hz}'][where] for k in ('v31', 'full')}
            actual = pack(truth[where])
            forecasts = forecast(heads, state, force, z, tensor, nets, frequency)
            for name in METHODS:
                values = []
                for seed in SEEDS:
                    q = forecasts[seed][name].double()
                    angle = torch.rad2deg(logarithm(product(conjugate(actual), q)).norm(dim=-1))
                    values.append(angle.numpy().reshape(len(state), 5, -1).transpose(0, 2, 1))
                errors[name][where] = np.mean(values, axis=0)
            errors['probability'][where] = np.mean([v['probability'] for v in forecasts.values()], axis=0)
            np.add.at(visits, where, 1)
        if not (visits == 1).all() or not np.isfinite(list(errors.values())).all():
            raise ValueError('Missing or duplicated camera prediction')
        rates.append(errors)
    fast = np.repeat(mask, 10, axis=1)[..., None]
    result = {}
    for name in METHODS:
        slow, quick = [paths[name] for paths in rates]
        stats = {}
        for rate, estimate in zip(RATES, (slow, np.where(fast, quick, slow), quick)):
            restricted = (estimate*repeated).sum((1, 2))/repeated.sum((1, 2))
            stats[rate] = dict(angle_deg=float(estimate.mean()), repeat_body_deg=float(restricted.mean()))
            if name == 'v46':
                for metric, value in stats[rate].items():
                    compare(value, allocation[metric][rate], 'V46 replay')
            if name == 'v48':
                compare(stats[rate], previous['metrics']['full'][rate], 'V48 camera replay')
        result[name] = stats
    event = {}
    slow, quick = [paths['probability'] for paths in rates]
    for rate, prediction in zip(RATES, (slow, np.where(fast, quick, slow), quick)):
        values = measure(contacts, prediction)
        event[rate] = {k: float(np.mean(v)) for k, v in values.items()}
    return dict(metrics=result, event=event, prevalence=float(contacts.mean()),
                schedule=allocation['schedule'], source=old['source'], archive=old['archive'])


def audit(root, publish=False):
    torch.set_num_threads(1)
    path = root/'camera.json'
    if publish and path.exists():
        raise FileExistsError(path)
    original = read(PRIOR/'camera.json')['cohorts']
    nets = models(root)
    prior = read(OLD/'camera.json')['cohorts']
    frequency = read(root/'scores.json')['event_baselines']['frequency']
    rows = {k: cohort(k, original[k], nets, prior[k], frequency) for k in TEST}
    means = {m: {r: {field: float(np.mean([d['metrics'][m][r][field] for d in rows.values()]))
                      for field in ('angle_deg', 'repeat_body_deg')} for r in RATES} for m in METHODS}
    event = {r: {field: float(np.mean([v['event'][r][field] for v in rows.values()]))
                 for field in ('average_precision', 'brier', 'predicted_fraction', 'log_loss')} for r in RATES}
    result = dict(cohorts=rows, means=means, v46_schedule=_digest(PRIOR/'camera.json'),
                  scores=_digest(root/'scores.json'), events=event,
                  prevalence=float(np.mean([v['prevalence'] for v in rows.values()])))
    print(means, flush=True)
    if publish:
        save(path, result)
    else:
        compare(result, read(path), 'V50 fixed camera schedules')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    audit(args.root, args.publish)
