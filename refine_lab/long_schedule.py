"""A fixed RGB-D acquisition budget shared across eight parallel worlds."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from horizon_lab.long_visual_inputs import FRAMES, SPLIT, initial_data, load, segments
from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.score import distance
from recursive_lab.pack import _digest
from sequence_lab.long_cache import EXPERTS, FROZEN
from .long_score import HORIZON, OLD, PRIOR_SEEDS, forecast, prior_models, repeated_bodies
from .long_train import SEEDS, base_models, checkpoints

FAST, SIMULATIONS, RNG = 4, 5000, 42105


def urgency(paths):
    """Preview known commands with the 1 Hz experts. No future images or impulses."""
    a, b = [paths[k+'_1'].reshape(8, -1, 10, 5, 7) for k in EXPERTS]
    # 1 and 5 Hz receive their first different observation after bin 2.
    def turn(x):
        return distance(x[:, :, 2:], x[:, :, 1:-1])[1]
    disagreement = distance(a[:, :, 2:], b[:, :, 2:])[1]
    return (disagreement+.125*(turn(a)+turn(b))).mean((2, 3))


def assign(rank, valid):
    """Choose four fast streams each second, retaining a stream after a lost reset.

    rank is [policies, worlds, seconds]. valid contains success flags at the
    START of each second. Ties are deterministic and use the lowest index.
    """
    if (rank.ndim != 3 or rank.shape[1:] != valid.shape or valid.shape[0] != 8
            or not valid[:, 0].all() or not np.isfinite(rank).all()):
        raise ValueError('Expected eight parallel streams with an initial state')
    result = np.zeros_like(rank, dtype=bool)
    for i in range(rank.shape[-1]):
        priority = rank[:, :, i].copy()
        if i:
            previous = result[:, :, i-1]
            priority = np.where(valid[:, i], priority, np.where(previous, np.inf, -np.inf))
        ids = np.argsort(-priority, kind='stable')[:, :FAST]
        result[np.arange(len(rank))[:, None], ids, i] = True
    return result


def counts(mask, updates):
    world, seconds = mask.shape
    if mask.dtype != bool or not (mask.sum(0) == FAST).all():
        raise ValueError('Wrong refresh budget')
    # Four optional slots per second. The shared whole-second slot at the very
    # end of the movie is absent because there is no subsequent prediction.
    slots = np.repeat(mask, 5, axis=1)[:, :-1]
    slots[:, 4::5] = True
    valid = np.isfinite(updates).all((2, 3))
    if slots.shape != valid.shape:
        raise ValueError('Camera count mismatch')
    return dict(scheduled=int(slots.sum()), accepted=int((slots & valid).sum()),
                by_world=slots.sum(1).tolist(), seconds=seconds, streams=world)


def predictions(root, layout, updates, physical, truth, inputs):
    initial, force, z = inputs
    memory = base_models(OLD)['memory']
    old = {run: {'graph': prior_models(HORIZON, run)['graph']} for run in PRIOR_SEEDS}
    nets = {k: v for k, v in checkpoints(root).items() if k.startswith('hard_')}
    by_rate = []
    for hz in (1, 5):
        trajectories = {k: np.full(truth.shape, np.nan) for k in nets}
        seen = np.zeros((8, FRAMES), int)
        for state, commands, latent, target in segments(initial, force, z, updates, hz):
            heads = {name: physical[f'{name}_{hz}'][target] for name in EXPERTS}
            paths = forecast(heads, state, commands, layout, latent, memory, old, nets)
            for key in nets:
                trajectories[key][target] = paths[key]
            np.add.at(seen, target, 1)
        if not (seen == 1).all() or len(trajectories) != len(SEEDS):
            raise ValueError('Incomplete schedule')
        by_rate.append(np.mean([distance(x, truth) for x in trajectories.values()], axis=0))
    return by_rate


def metric(slow, fast, assignment, mask):
    """Mean across worlds, each averaging its own eligible body frames."""
    diff = (slow-fast)*mask
    support = mask.sum((1, 2))
    if (support == 0).any():
        raise ValueError('Empty metric population')
    slow_mean = float(((slow*mask).sum((1, 2))/support).mean())
    gain = diff.reshape(8, -1, 10, 5).sum((2, 3))/support[:, None]
    values = slow_mean-(assignment*gain).sum(2).mean(1)
    return dict(one_hz=slow_mean, five_hz=slow_mean-float(gain.sum(1).mean()),
                adaptive=float(values[0]), randomized_mean=float(values[1:].mean()),
                random_interval95=np.percentile(values[1:], [2.5, 97.5]).tolist(),
                random_equal_or_better=int((values[1:] <= values[0]).sum()))


def assess(root, layout, updates, physical, truth, pair, inputs):
    priority = urgency(physical)
    enabled = np.c_[np.ones(8, bool), np.isfinite(updates[:, 4::5]).all((2, 3))]
    random = np.random.default_rng(RNG).random((SIMULATIONS, *priority.shape))
    allocation = assign(np.concatenate((priority[None], random)), enabled)
    schedule = counts(allocation[0], updates)
    repeated = repeated_bodies(pair)
    a, b = predictions(root, layout, updates, physical, truth, inputs)
    all_frames = np.ones_like(repeated)
    result = dict(xyz_mm=metric(a[0], b[0], allocation, all_frames),
                  angle_deg=metric(a[1], b[1], allocation, all_frames),
                  repeat_body_deg=metric(a[1], b[1], allocation, repeated))
    print(schedule, result, flush=True)
    return dict(scores_sha256=_digest(root/'scores.json'), seed=RNG,
                random_schedules=SIMULATIONS, schedule=schedule,
                urgency=priority.tolist(), can_switch=enabled.tolist(),
                selected_fast=allocation[0].tolist(), metrics=result)


def evaluate(root):
    torch.set_num_threads(1)
    layout, updates, physical = load(HORIZON)
    with np.load(FROZEN/f'data/{SPLIT}.npz', allow_pickle=False) as d:
        result = assess(root, layout, updates, physical, d['state'][:8, 12::12, :, :7],
                        d['pair'][:8], initial_data())
    original = read(root/'scores.json')['camera']['rates']
    for name, stats in result['metrics'].items():
        for tag, hz in [('one_hz', '1'), ('five_hz', '5')]:
            compare(stats[tag], original[hz]['means']['hard'][name], 'fixed schedule')
    return dict(**result, camera_sha256=_digest(HORIZON/'visual.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    path = args.root/'schedule.json'
    if args.publish:
        if path.exists():
            raise FileExistsError(path)
        save(path, evaluate(args.root))
    else:
        compare(evaluate(args.root), read(path), 'RGB-D allocation')
