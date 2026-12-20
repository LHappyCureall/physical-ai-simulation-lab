"""Compare reset, V46 and V48 rotation forecasts using identical archived RGB-D bursts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from horizon_lab.long_model import conjugate, logarithm, product
from object_lab.score import save
from passage_lab import long_score as v46
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest
from refine_lab import long_score as v42
from refine_lab.long_schedule import counts
from sequence_lab.long_cache import REFERENCE
from steer_lab.long_inputs import TEST, initial_data, intervals, read_archive, source
from .long_memory import verify
from .long_score import hypotheses, pack
from .long_train import PRIOR, SEEDS, checkpoints, inertia

METHODS = ('hold', 'v46', 'full')
RATES = ('one_hz', 'adaptive', 'five_hz')


@torch.no_grad()
def cohort(key, old, nets):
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
        repeated = v42.repeated_bodies(d['pair'][:8])
    rates = []
    for hz in (1, 5):
        errors = {k: np.full(repeated.shape, np.nan) for k in METHODS}
        visits = np.zeros(repeated.shape[:2], int)
        for state, force, z, where in intervals(sensors, updates, hz):
            tensor = inertia(ids[where[0][:, 0]], z)
            heads = {k: cached[f'{k}_{hz}'][where] for k in ('v31', 'full')}
            actual = pack(truth[where])
            forecasts = hypotheses(heads, state, force, z, tensor, *nets)
            values = {}
            for name, q in forecasts:
                if name != 'hold' and not name.startswith(('v46_', 'full_')):
                    continue
                angle = torch.rad2deg(logarithm(product(conjugate(actual), q.double())).norm(dim=-1))
                values[name] = angle.numpy().reshape(len(state), 5, -1).transpose(0, 2, 1)
            errors['hold'][where] = values['hold']
            for label, seeds in [('v46', v46.SEEDS), ('full', SEEDS)]:
                errors[label][where] = np.mean([values[f'{label}_{s}'] for s in seeds], axis=0)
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
        result[name] = stats
    return dict(metrics=result, schedule=allocation['schedule'], source=old['source'], archive=old['archive'])


def audit(root, publish=False):
    torch.set_num_threads(1)
    path = root/'camera.json'
    if publish and path.exists():
        raise FileExistsError(path)
    original = read(PRIOR/'camera.json')['cohorts']
    nets = (v42.base_models(v42.OLD)['memory'], v46.checkpoints(PRIOR),
            checkpoints(root), verify(root))
    rows = {k: cohort(k, original[k], nets) for k in TEST}
    means = {m: {r: {field: float(np.mean([d['metrics'][m][r][field] for d in rows.values()]))
                      for field in ('angle_deg', 'repeat_body_deg')} for r in RATES} for m in METHODS}
    result = dict(cohorts=rows, means=means, v46_schedule=_digest(PRIOR/'camera.json'),
                  memory=_digest(root/'memory.json'))
    print(means, flush=True)
    if publish:
        save(path, result)
    else:
        compare(result, read(path), 'V48 fixed camera schedules')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    audit(args.root, args.publish)
