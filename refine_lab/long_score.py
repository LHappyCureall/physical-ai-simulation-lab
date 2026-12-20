"""V42 whole-world and camera replay comparisons on frozen angular checkpoints."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from constrained_lab.separate import repair
from horizon_lab.long_gate import apply
from horizon_lab.long_score import (KEYS, OLD, SEEDS as PRIOR_SEEDS, checkpoints as prior_models,
                                    experts, forecast as prior_forecast, world_metrics)
from horizon_lab.long_visual import before_bursts
from horizon_lab.long_visual_inputs import FRAMES, RATES, SPLIT, initial_data, load, segments
from implicit_lab.predict import inputs
from object_lab.diagnostics import paired
from object_lab.model import CENTER, WIDTH
from object_lab.protocol import SPLITS
from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.score import distance, project
from recursive_lab.pack import _digest
from sequence_lab.long_cache import EXPERTS, FROZEN, REFERENCE
from spatial_lab.score import impacts
from .long_blind import KEY, archive
from .long_train import (MODES, SEEDS, base_models, checkpoints, dataset, observations)

HORIZON = REFERENCE/'horizon/long'
CONTROLS = ('memory', 'v40_clip', 'uniform', 'ungated')


@torch.no_grad()
def forecast(heads, initial, force, layout, z, memory, old, models):
    """Run all methods at the same forecast origin, with cold recurrent states."""
    raw = prior_forecast(heads, initial, force, layout, z, memory, old)
    result = {'memory': raw['memory']}
    for run in PRIOR_SEEDS:
        result[f'v40_clip_{run}'] = apply(heads, raw['equal'], raw[f'{run}_graph'], layout, z)[0]
    a, b = (heads[name] for name in EXPERTS)
    x, base, gain = observations(a, b, initial, z, force, 120, memory)
    mass = CENTER[0]+WIDTH[0]*z[..., 0].clip(-1., 1.)
    worlds, ticks, n = a.shape[:3]

    def predict(net, gate):
        q = net(x, base, gate)[0]
        pose = torch.cat((base[..., :3], q), -1).reshape(worlds, n, ticks, 7)
        poses = pose.transpose(1, 2).numpy().astype('d')
        return repair(project(poses, layout), layout, mass)

    for key, net in models.items():
        result[key] = predict(net, gain)
        if key.startswith('hard_'):
            result[key.replace('hard_', 'ungated_')] = predict(net, torch.ones_like(gain))
    return result


def repeated_bodies(pair):
    """Repeated impacts at 120 Hz, scored on the bodies actually involved.

    Count an onset after 12 quiet ticks for that body. A sample in overlapping
    one-second windows contributes once. No incomplete windows at the end.
    """
    hit = (pair > .001).any(-1)
    if hit.ndim != 3 or hit.shape[1] % 12 or pair.shape[-1] != hit.shape[-1]:
        raise ValueError('Incomplete 120 Hz impulse trace')
    worlds, ticks, bodies = hit.shape
    mask = np.zeros((worlds, ticks//12, bodies), bool)
    for i in range(worlds):
        for j in range(bodies):
            active = np.flatnonzero(hit[i, :, j])
            repeated = active[1:][np.diff(active) > 12]//12
            for t in repeated:
                if t+10 <= ticks//12:
                    mask[i, t:t+10, j] = True
    return mask


def pooled(rows, seeds, mode):
    """Average matched errors at each world, keeping the number of worlds fixed."""
    return {k: np.mean([rows[f'{mode}_{seed}'][k] for seed in seeds], axis=0)
            for k in rows['memory']}


def summarize(label, paths, truth, pair, camera=False):
    events = impacts(pair)
    mask = repeated_bodies(pair)
    support = mask.sum((1, 2))
    active = support > 0
    rows = {}
    for name, path in paths.items():
        if path.shape != truth.shape or not np.isfinite(path).all():
            raise ValueError('Invalid forecast coverage')
        np.testing.assert_allclose(np.linalg.norm(path[..., 3:], axis=-1), 1., atol=2.e-5)
        rows[name] = world_metrics(path, truth, events)
        if active.any():
            deg = distance(path, truth)[1]
            rows[name]['repeat_body_deg'] = (deg*mask).sum((1, 2))[active]/support[active]
        if camera:
            rows[name].update(before_bursts(path, truth, 5))
    rows['v40_clip'] = pooled(rows, PRIOR_SEEDS, 'v40_clip')
    for mode in (*MODES, 'ungated'):
        rows[mode] = pooled(rows, SEEDS, mode)
    means = {k: {m: float(v.mean()) for m, v in values.items()} for k, values in rows.items()}
    per_world = {k: {m: v.tolist() for m, v in values.items()} for k, values in rows.items()}
    effects = {k: {m: paired(v, rows['hard'][m]) for m, v in rows[k].items()} for k in CONTROLS}
    for name in (*CONTROLS, 'hard'):
        print(label, name, {k: round(v, 5) for k, v in means[name].items()}, flush=True)
    return dict(worlds=len(truth), seconds=truth.shape[1]//10, bodies=truth.shape[2],
                repeat_body_frames=support.tolist(), repeat_worlds=np.flatnonzero(active).tolist(),
                events={k: events[k] for k in ('2', '8')}, means=means,
                per_world=per_world, baseline_minus_hard=effects)


def blind(root, key, nets):
    if key == KEY:
        heads, digest = archive(root)
        src = root
    else:
        src, heads, hashes = experts(HORIZON, key)
        digest = hashes
    initial, force, layout, _, z = inputs(src, key)
    paths = forecast(heads, initial, force, layout, z, *nets)
    file = src/f'data/{key}.npz'
    with np.load(file, allow_pickle=False) as d:
        result = summarize(key, paths, d['state'][:, 12::12, :, :7], d['pair'])
    result.update(source=_digest(file), experts=digest, seed=SPLITS[key][-1])
    if key != KEY:
        old = read(HORIZON/'exploratory.json')['blind'][key]['means']
        compare(result['means']['memory']['angle_deg'], old['memory']['angle_deg'], 'V38')
        compare(result['means']['v40_clip']['angle_deg'], old['gated']['angle_deg'], 'V40 clip')
    return result


def camera(nets):
    layout, updates, physical = load(HORIZON)
    initial, force, z = initial_data()
    with np.load(FROZEN/f'data/{SPLIT}.npz', allow_pickle=False) as d:
        truth = d['state'][:8, 12::12, :, :7]
        pair = d['pair'][:8]
    scores = {}
    for hz in RATES:
        coverage, paths = np.zeros((8, FRAMES), int), {}
        for state, commands, latent, target in segments(initial, force, z, updates, hz):
            heads = {name: physical[f'{name}_{hz}'][target] for name in EXPERTS}
            for name, pred in forecast(heads, state, commands, layout, latent, *nets).items():
                if name not in paths:
                    paths[name] = np.full(truth.shape, np.nan)
                paths[name][target] = pred
            np.add.at(coverage, target, 1)
        if not (coverage == 1).all():
            raise ValueError('Missing or duplicated frames')
        row = summarize(f'{hz} Hz', paths, truth, pair, camera=True)
        valid = np.isfinite(updates[:, 5//hz-1::5//hz]).all((2, 3)) if hz else np.zeros((8, 0), bool)
        row.update(accepted=int(valid.sum()), scheduled=int(valid.size))
        old = read(HORIZON/'exploratory.json')['camera'][str(hz)]['means']
        compare(row['means']['memory']['angle_deg'], old['memory']['angle_deg'], 'V38 visual')
        compare(row['means']['v40_clip']['angle_deg'], old['gated']['angle_deg'], 'V40 clip visual')
        scores[str(hz)] = row
    gains = {f'{a}_minus_{b}': {k: paired(v, scores[b]['per_world']['hard'][k])
                               for k, v in scores[a]['per_world']['hard'].items()}
             for a, b in [('0', '1'), ('1', '5')]}
    return dict(source=_digest(HORIZON/'visual.json'), split=SPLIT, rates=scores, effects=gains)


def audit(root, publish=False, retrain=None):
    torch.set_num_threads(1)
    target = root/'scores.json'
    if publish and target.exists():
        raise FileExistsError(target)
    nets = (base_models(OLD)['memory'],
            {run: {'graph': prior_models(HORIZON, run)['graph']} for run in PRIOR_SEEDS},
            checkpoints(root, dataset(retrain) if retrain else None))
    result = dict(training=_digest(root/'training.json'), frozen_base=_digest(OLD/'memory.npz'),
                  frozen_v40={k: _digest(HORIZON/k/'training.json') for k in PRIOR_SEEDS},
                  protocol='Three training seeds averaged per world. Baseline minus hard. '
                           '10000 paired world bootstrap draws, seed 18117, percentile 95% intervals.',
                  primary=KEY, open_loop={key: blind(root, key, nets) for key in (KEY, *KEYS)},
                  camera=camera(nets))
    if publish:
        save(target, result)
    else:
        compare(result, read(target), 'V42 long prediction')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--retrain', type=Path)
    args = parser.parse_args()
    audit(args.root, args.publish, args.retrain)
