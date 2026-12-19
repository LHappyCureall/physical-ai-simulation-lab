"""Exploratory post hoc SO(3) trust region. No parameter fitting or model updates."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from constrained_lab.separate import repair
from implicit_lab.predict import inputs
from object_lab.diagnostics import paired
from object_lab.model import CENTER, WIDTH
from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.score import project
from recursive_lab.pack import _digest
from sequence_lab.long_cache import EXPERTS, FROZEN
from sequence_lab.long_score import checkpoints as earlier
from spatial_lab.score import impacts
from .long_score import KEYS, OLD, SEEDS, average_seeds, checkpoints, experts, forecast, world_metrics
from .long_visual import before_bursts, trajectories
from .long_visual_inputs import RATES, SPLIT, initial_data, load


def gate(a, b, midpoint, graph):
    """Cap the graph innovation at half the physical experts' separation."""
    if a.shape[-1] != 4 or any(x.shape != a.shape for x in (b, midpoint, graph)):
        raise ValueError('Expected matching XYZW orientation sequences')
    left, right, mid, proposed = [Rotation.from_quat(x.reshape(-1, 4)) for x in (a, b, midpoint, graph)]
    budget = .5*(left.inv()*right).magnitude()
    innovation = (mid.inv()*proposed).as_rotvec()
    angle = np.linalg.norm(innovation, axis=-1)
    clipped = angle > budget
    out = graph.reshape(-1, 4).astype('d', copy=True)
    if clipped.any():
        step = innovation[clipped]*(budget[clipped]/angle[clipped])[:, None]
        out[clipped] = (mid[clipped]*Rotation.from_rotvec(step)).as_quat()
    return out.reshape(a.shape), clipped.reshape(a.shape[:-1])


def apply(heads, midpoint, graph, layout, z):
    a, b = (heads[name] for name in EXPERTS)
    quat, clipped = gate(a[..., 3:], b[..., 3:], midpoint[..., 3:], graph[..., 3:])
    pose = np.concatenate((.5*(a[..., :3]+b[..., :3]), quat), axis=-1)
    mass = CENTER[0]+WIDTH[0]*z[..., 0].clip(-1., 1.)
    return repair(project(pose, layout), layout, mass), int(clipped.sum())


def analyze(heads, paths, z, layout, source, key, reference, visual=False):
    changed = {}
    for run in SEEDS:
        paths[run+'_gated'], changed[run] = apply(heads, paths['equal'], paths[run+'_graph'], layout, z)
    with np.load(source/f'data/{key}.npz', allow_pickle=False) as data:
        truth = data['state'][:len(z), 12::12, :, :7]
        events = impacts(data['pair'][:len(z)])
    stats = {}
    for name, path in paths.items():
        if name in ('hold', 'full') or name.endswith('_local'):
            continue
        row = world_metrics(path, truth, events)
        if visual:
            row.update(**before_bursts(path, truth, 1), **before_bursts(path, truth, 5))
        stats[name] = row
    for mode in ('graph', 'gated'):
        stats[mode] = average_seeds(stats, mode)
    means = {name: {k: float(x.mean()) for k, x in row.items()} for name, row in stats.items()}
    for name in ('equal', 'memory', 'graph'):
        compare(means[name], reference['means'][name], 'original '+name)
    paired_effects = {name: {k: paired(x, stats['gated'][k]) for k, x in stats[name].items()}
                      for name in ('equal', 'memory', 'graph')}
    print(key, means['gated'], changed, flush=True)
    return dict(clipped_body_frames=changed, body_frames=int(np.prod(truth.shape[:-1])),
                means=means, gated_by_world={k: x.tolist() for k, x in stats['gated'].items()},
                baseline_minus_gated=paired_effects)


def evaluate(root):
    torch.set_num_threads(1)
    all_models = {run: checkpoints(root, run) for run in SEEDS}
    models = {run: {'graph': nets['graph']} for run, nets in all_models.items()}
    memory = earlier(OLD)['memory']
    visual = read(root/'visual_scores.json')
    blind = read(root/'scores.json')
    digests = {run: _digest(root/run/'training.json') for run in SEEDS}
    if (digests != blind['training'] or digests != visual['training']
            or visual['inputs_sha256'] != _digest(root/'visual.json')):
        raise ValueError('Original training or camera inputs changed')
    layout, updates, physical = load(root)
    initial, force, z = initial_data()
    report = dict(exploratory=True, rule='Clip graph angular innovation to half expert disagreement',
                  scores_sha256=_digest(root/'scores.json'), visual_scores_sha256=_digest(root/'visual_scores.json'),
                  aggregation='Same world-level and training-seed aggregation as the original scores',
                  camera={}, blind={})
    for hz in RATES:
        paths = trajectories(layout, updates, physical, initial, force, z, hz, memory, models)
        heads = {k: physical[f'{k}_{hz}'] for k in EXPERTS}
        report['camera'][str(hz)] = analyze(heads, paths, z, layout, FROZEN, SPLIT,
                                            visual['rates'][str(hz)], visual=True)
    for key in KEYS:
        src, heads, hashes = experts(root, key)
        old = blind['test'][key]
        if hashes != old['archives'] or old['source'] != _digest(src/f'data/{key}.npz'):
            raise ValueError('Original expert paths or source changed')
        initial, force, layout, _, z = inputs(src, key)
        paths = forecast(heads, initial, force, layout, z, memory, models)
        report['blind'][key] = analyze(heads, paths, z, layout, src, key, old)
    return report


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    path = args.root/'exploratory.json'
    if args.publish:
        if path.exists():
            raise FileExistsError(path)
        save(path, evaluate(args.root))
    else:
        compare(evaluate(args.root), read(path), 'exploratory gate')
