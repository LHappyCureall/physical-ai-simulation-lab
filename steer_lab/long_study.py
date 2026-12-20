"""V43/V44 acquisition value learning and held-out RGB-D schedule audit."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from horizon_lab.long_visual_inputs import SPLIT, load
from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.score import distance
from recursive_lab.pack import _digest
from refine_lab.long_replicate import COHORTS, sources
from refine_lab.long_schedule import SIMULATIONS, RNG, assign, counts, metric, urgency
from refine_lab.long_score import HORIZON, OLD, repeated_bodies
from refine_lab.long_train import base_models, checkpoints, observations
from sequence_lab.long_cache import EXPERTS, FROZEN, REFERENCE
from .long_inputs import TEST, initial_data, intervals, read_archive, source
from .long_value import fit, preview, score

PRIOR = REFERENCE/'refine/long'
TRAIN = (SPLIT, *COHORTS)


@torch.no_grad()
def errors(inputs, updates, physical, truth, nets):
    """Angular error is independent of the optional position-only SAT projection."""
    memory, heads = nets
    rates = []
    for hz in (1, 5):
        errors = np.full((len(heads), *truth.shape[:-1]), np.nan)
        visits = np.zeros(truth.shape[:2], int)
        for state, force, z, where in intervals(inputs, updates, hz):
            a, b = [physical[f'{k}_{hz}'][where] for k in EXPERTS]
            x, pose, gain = observations(a, b, state, z, force, 120, memory)
            for j, net in enumerate(heads):
                rotation = net(x, pose, gain)[0].numpy().reshape(len(state), 5, a.shape[1], 4)
                result = np.concatenate((a[..., :3], rotation.transpose(0, 2, 1, 3)), axis=-1)
                errors[j][where] = distance(result, truth[where])[1]
            np.add.at(visits, where, 1)
        if (visits != 1).any() or not np.isfinite(errors).all():
            raise ValueError('Invalid readout coverage')
        rates.append(errors.mean(0))
    return rates


def cohort(key, root, nets):
    baseline = None
    if key == SPLIT:
        _, updates, physical = load(HORIZON)
        data = FROZEN/f'data/{key}.npz'
        baseline = read(PRIOR/'schedule.json')
        archive = HORIZON/'visual.npz'
    else:
        if key in COHORTS:
            _, data, hashes = sources(key)
            _, physical = read_archive(PRIOR, key, hashes)
            baseline = read(PRIOR/f'{key}.json')['results']
            archive = PRIOR/f'{key}.npz'
        else:
            _, data, hashes = source(key)
            _, physical = read_archive(root, key, hashes)
            archive = root/f'{key}.npz'
        updates = physical.pop('updates')
    # The scheduler can observe whether this whole-second frame arrived before
    # deciding. At a missed update, freeze the previous assignment for that world.
    enabled = np.c_[np.ones(8, bool), np.isfinite(updates[:, 4::5]).all((2, 3))]
    rank = urgency(physical)
    x = preview(physical)
    inputs = initial_data(data)
    w = inputs[1].reshape(8, -1, 120, 5, 3)
    force = np.linalg.norm(w, axis=-1).sum((2, 3))
    # Labels and evaluation masks are isolated from the acquisition features.
    with np.load(data, allow_pickle=False) as d:
        truth = d['state'][:8, 12::12, :, :7]
        repeated = repeated_bodies(d['pair'][:8])
    slow, fast = errors(inputs, updates, physical, truth, nets)
    if baseline:
        for label, matrix in [('one_hz', slow), ('five_hz', fast)]:
            compare(float(matrix.mean()), baseline['metrics']['angle_deg'][label], key)
        np.testing.assert_array_equal(assign(rank[None], enabled)[0], baseline['selected_fast'])
    return dict(key=key, x=x, prior=rank, force=force, enabled=enabled, updates=updates,
                slow=slow, fast=fast, repeated=repeated, archive=_digest(archive), source=_digest(data))


def evaluate(row, model):
    pred = score(model, row['x'])
    policies = dict(commands=row['force'], v42=row['prior'], value=pred)
    random = np.random.default_rng(RNG).random((SIMULATIONS, *pred.shape))
    mask = assign(np.concatenate((np.stack(list(policies.values())), random)), row['enabled'])
    result = {}
    for j, name in enumerate(policies):
        alloc = np.concatenate((mask[j:j+1], mask[len(policies):]))
        selection = counts(alloc[0], row['updates'])
        stats = {}
        for key, support in (('angle_deg', np.ones_like(row['repeated'])),
                             ('repeat_body_deg', row['repeated'])):
            stats[key] = metric(row['slow'], row['fast'], alloc, support)
        result[name] = dict(**stats, schedule=selection, selected_fast=alloc[0].tolist())
    return dict(policies=result, scores=pred.tolist(), source=row['source'], archive=row['archive'],
                enabled=row['enabled'].tolist(), repeat_frames=row['repeated'].sum((1, 2)).tolist())


def summary(rows):
    data = [r['policies'] for r in rows.values()]
    result = {}
    for metric_name in ('angle_deg', 'repeat_body_deg'):
        values = {k: float(np.mean([v[k][metric_name]['adaptive'] for v in data])) for k in data[0]}
        values.update({k: float(np.mean([v['value'][metric_name][k] for v in data]))
                       for k in ('one_hz', 'five_hz', 'randomized_mean')})
        result[metric_name] = values
    return result


def run(root, *, publish=False, training=False):
    torch.set_num_threads(1)
    fitted = root/'value.json'
    audit = root/'evaluation.json'
    target = fitted if training else audit
    if publish and target.exists():
        raise FileExistsError(target)
    heads = [v for k, v in checkpoints(PRIOR).items() if k.startswith('hard_')]
    nets = base_models(OLD)['memory'], heads
    if training:
        train = [cohort(k, root, nets) for k in TRAIN]
        cv = {row['key']: evaluate(row, fit([s for s in train if row is not s])) for row in train}
        result = dict(model=fit(train), training_sha256=_digest(PRIOR/'training.json'),
                      training=list(TRAIN), test=list(TEST), seed=RNG, schedules=SIMULATIONS,
                      leave_one_out=cv, summary=summary(cv))
    else:
        meta = read(fitted)
        if (meta['training'] != list(TRAIN) or meta['test'] != list(TEST)
                or meta['training_sha256'] != _digest(PRIOR/'training.json')
                or meta['seed'] != RNG or meta['schedules'] != SIMULATIONS
                or set(TRAIN).intersection(TEST)):
            raise ValueError('Changed fit protocol')
        held = {k: evaluate(cohort(k, root, nets), meta['model']) for k in TEST}
        result = dict(fit_sha256=_digest(fitted), cohorts=held, summary=summary(held))
    print(result['summary'])
    if publish:
        save(target, result)
    else:
        compare(result, read(target), 'V43 camera value')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--training', action='store_true')
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    run(args.root, publish=args.publish, training=args.training)
