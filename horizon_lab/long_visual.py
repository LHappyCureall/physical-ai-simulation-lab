"""Compare frozen rotational readouts at equal RGB-D budgets on 24 s F33FIVE."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from object_lab.diagnostics import paired
from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.score import distance
from recursive_lab.pack import _digest
from sequence_lab.long_cache import EXPERTS, FROZEN
from sequence_lab.long_score import checkpoints as earlier
from spatial_lab.score import impacts
from .long_score import OLD, average_seeds, checkpoints, forecast, world_metrics
from .long_train import MODES, SEEDS
from .long_visual_inputs import FRAMES, RATES, SPLIT, initial_data, load, segments

REPORT = ('hold', 'full', 'equal', 'memory', 'local', 'graph')


def trajectories(layout, updates, physical, initial, force, z, hz, memory, models):
    """Refresh readouts at the same accepted instants as their physical inputs."""
    predictions = {}
    covered = np.zeros((8, FRAMES), dtype=np.int32)
    for state, commands, latent, target in segments(initial, force, z, updates, hz):
        heads = {name: physical[f'{name}_{hz}'][target] for name in EXPERTS}
        paths = forecast(heads, state, commands, layout, latent, memory, models)
        paths.update(hold=state[:, None, :, :7], full=heads['full'])
        for name, result in paths.items():
            if name not in predictions:
                predictions[name] = np.full((8, FRAMES, 5, 7), np.nan)
            predictions[name][target] = result
        covered[target] += 1
    if not np.all(covered == 1) or not all(np.isfinite(x).all() for x in predictions.values()):
        raise ValueError('Missing or duplicate target frames')
    return predictions


def before_bursts(path, truth, hz):
    """The final 24.0 s sample has no burst. Retain unsuccessful scheduled updates."""
    if hz not in (1, 5):
        raise ValueError('Expected a 1 or 5 Hz schedule')
    sl = slice(10//hz-1, -1, 10//hz)
    mm, deg = distance(path[:, sl], truth[:, sl])
    return {f'boundary_{hz}hz_mm': mm.mean((1, 2)), f'boundary_{hz}hz_deg': deg.mean((1, 2))}


def summary(predictions, truth, events, updates, hz):
    raw = {name: dict(**world_metrics(path, truth, events),
                     **before_bursts(path, truth, 1), **before_bursts(path, truth, 5))
           for name, path in predictions.items()}
    values = dict(**raw, **{mode: average_seeds(raw, mode) for mode in MODES})
    means = {name: {k: float(x.mean()) for k, x in vec.items()} for name, vec in values.items()}
    per_world = {name: {k: x.tolist() for k, x in vec.items()} for name, vec in values.items()}
    baseline = {name: {k: paired(x, values['graph'][k]) for k, x in values[name].items()}
                for name in REPORT if name != 'graph'}
    valid = np.isfinite(updates[:, 5//hz-1::5//hz]).all((2, 3)) if hz else np.zeros((8, 0), bool)
    for name in REPORT:
        print(hz, name, round(means[name]['xyz_mm'], 4), round(means[name]['angle_deg'], 4), flush=True)
    return dict(scheduled=int(valid.size), accepted=int(valid.sum()), frames_per_world=truth.shape[1],
                means=means, per_world=per_world, baseline_minus_graph=baseline)


def score(root):
    torch.set_num_threads(1)
    layout, updates, physical = load(root)
    initial, force, z = initial_data()
    models = {run: checkpoints(root, run) for run in SEEDS}
    memory = earlier(OLD)['memory']
    outputs = {hz: trajectories(layout, updates, physical, initial, force, z, hz, memory, models)
               for hz in RATES}
    with np.load(FROZEN/f'data/{SPLIT}.npz', allow_pickle=False) as raw:
        truth = raw['state'][:8, 12::12, :, :7]
        events = impacts(raw['pair'][:8])
    rates = {str(hz): summary(paths, truth, events, updates, hz) for hz, paths in outputs.items()}
    def rate_difference(low, high):
        a, b = rates[str(low)]['per_world'], rates[str(high)]['per_world']
        return {name: {key: paired(x, b[name][key]) for key, x in a[name].items()} for name in REPORT}
    return dict(split=SPLIT, worlds=8, seconds=24, bodies=5, hz=10,
                inputs_sha256=_digest(root/'visual.json'), memory_sha256=_digest(OLD/'memory.npz'),
                training={run: _digest(root/run/'training.json') for run in SEEDS},
                aggregation='Average errors over training seeds per world, then 10000 paired world '
                            'resamples with seed 18117 for 95% percentile intervals.',
                rates=rates, impact_windows={k: events[k] for k in ('2', '8')},
                open_minus_1hz=rate_difference(0, 1), one_minus_5hz=rate_difference(1, 5))


def audit(root, publish=False):
    target = root/'visual_scores.json'
    if publish and target.exists():
        raise FileExistsError(target)
    result = score(root)
    if publish:
        save(target, result)
    else:
        compare(result, read(target), '24 s RGB-D readouts')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    audit(args.root, args.publish)
