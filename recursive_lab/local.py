"""Teacher-initialized local impulse diagnostic, separate from open-loop rollouts.

A first or second recorded impact begins on transition t -> t+1. Supply
the measured state at t-2 once, then recurse freely. Step one reaches t,
before that recorded impulse. Step twelve reaches t+22.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from object_lab.model import free_sensor, identify
from pose_lab.score import distance
from unified_lab.shapes import catalog, offsets
from .engine import Engine
from .model import inputs, network, poses
from .pack import WEIGHTS, _digest, load_weights


STEPS = 12
PRE = 2
LOAD = 1.e-7


def _windows(pair):
    hit = (pair > .001).any((2, 3))
    rows = []
    for world, row in enumerate(hit):
        times = np.flatnonzero(row)
        if not len(times):
            continue
        # Preserve the event ordinal even if one window is out of bounds.
        starts = times[np.r_[True, np.diff(times) > 12]]
        for event, t in enumerate(starts[:2], 1):
            start = t-PRE
            if 0 <= start and start+2*STEPS <= len(row):
                rows.append((world, start, event))
    if not rows:
        raise ValueError('No complete impact windows')
    return np.asarray(rows, dtype=np.int64).T


def _sample(src):
    path = src/'r23five.npz'
    manifest = json.loads((src/'manifest.json').read_text(encoding='utf8'))
    digest = _digest(path)
    if digest != manifest['files'][path.name]['sha256']:
        raise ValueError('Recording checksum mismatch')
    with np.load(path, allow_pickle=False) as z:
        world, start, event = _windows(z['pair'])
        ids = z['ids']
        if not np.all(ids == ids[0]):
            raise ValueError('Expected a single layout across windows')
        layout = tuple(offsets(catalog()[i]) for i in ids[0])
        # No mass/friction labels. The incoming twist is measured; converting
        # to angular momentum uses inertia computed from the estimated mass.
        features = free_sensor(z['probe_state'], z['probe_force'])
        code = identify(features, load_weights(WEIGHTS), len(layout))[world]
        forces = z['force'][world[:, None], start[:, None]+np.arange(2*STEPS)]
        state = z['state']
        initial = state[world, start]
        target = state[world[:, None], start[:, None]+[2, 2*STEPS], :, :7]
    commands = torch.tensor(.5*(forces[:, ::2]+forces[:, 1::2]), dtype=torch.float64)
    return digest, world, event, initial, layout, code, commands, target


def _diagnostics(center, mass, d):
    """Audit only the contact stage. Gravity, damping and clamps are separate."""
    n = center.shape[1]
    loaded = (d['load'].reshape(len(center), -1, 4) > LOAD).sum(-1)
    pair = loaded[:, n:]
    impulse = d['impulse'][:, :4*n]
    support = d['point'][:, :4*n]
    dp = mass*d['dv']
    # Internal action/reaction moments cancel about a common world origin.
    # Subtract both the force and the moment applied by the external floor.
    linear = dp.sum(1)-impulse.sum(1)
    angular = (d['dL']+torch.linalg.cross(center, dp)).sum(1)
    angular = angular-torch.linalg.cross(support, impulse).sum(1)
    return dict(pair_steps=(pair > 0).sum(1), multipoint_pair_steps=(pair > 1).sum(1),
                multipoint_floor_steps=(loaded[:, :n] > 1).sum(1),
                linear_Ns=linear.norm(dim=-1), angular_Nms=angular.norm(dim=-1))


def _summary(xyz, ang, diagnostics, take):
    result = {}
    for index, name in enumerate(('step_1', 'step_12')):
        result[name] = dict(xyz_mm=float(xyz[take, index].mean()), angle_deg=float(ang[take, index].mean()))
    for key in ('pair_steps', 'multipoint_pair_steps', 'multipoint_floor_steps'):
        counts = diagnostics[key][take]
        result[key] = int(counts.sum())
        if key == 'pair_steps':
            result['loaded_windows'] = int((counts.sum(1) > 0).sum())
    for key in ('linear_Ns', 'angular_Nms'):
        result['max_balance_error_'+key] = float(diagnostics[key][take].max())
    return result


@torch.no_grad()
def _method(engine, initial, shape, commands, target, event, mode, net):
    state = initial
    saved, reports = [], []
    for step, force in enumerate(commands.transpose(0, 1), 1):
        before = state[0]
        state, diagnostics = engine.step(state, force, shape, net if mode == 'residual' else None,
                                         single=mode == 'single', diagnostics=True)
        reports.append(_diagnostics(before, shape[2], diagnostics))
        if step in (1, STEPS):
            saved.append(poses(state[0].numpy(), state[1].numpy()))
    prediction = np.stack(saved, axis=1)
    xyz, ang = distance(prediction, target)
    diagnostics = {k: torch.stack([d[k] for d in reports], 1).numpy() for k in reports[0]}
    result = _summary(xyz, ang, diagnostics, slice(None))
    result['impacts'] = {str(k): _summary(xyz, ang, diagnostics, event == k)
                         for k in (1, 2) if (event == k).any()}
    return result


def _evaluate(root, weights):
    torch.set_num_threads(1)
    digest, world, event, initial, layout, code, commands, truth = _sample(root/'data')
    state, shape = inputs(initial, layout, code)
    net = network(load_weights(weights))
    engine = Engine(len(layout), 'cpu', torch.float64)
    methods = {mode: _method(engine, state, shape, commands, truth, event, mode, net)
               for mode in ('single', 'multi', 'residual')}
    return dict(split='r23five', source_sha256=digest, model_sha256=_digest(weights),
                encoder_sha256=_digest(WEIGHTS), worlds=int(len(np.unique(world))), windows=len(event),
                first=int((event == 1).sum()), second=int((event == 2).sum()),
                selection='First two scene pair impulses >0.001 N s separated by 12 quiet ticks.',
                initialization='Measured position, rotation, linear and angular velocity at t-2 only. '
                               'Properties estimated from a separate one-second probe.',
                timing='12 steps at 60 Hz. Step 1 is t before recorded impact, step 12 is t+22 at 120 Hz.',
                balance='Impulse stage only, subtracting floor support moments before rest or wall clamps.',
                load_threshold_Ns=LOAD, methods=methods)


def evaluate(root):
    root = Path(root)
    return _evaluate(root, root/'model/weights.npz')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--weights', type=Path, help='Explicit preview network')
    args = parser.parse_args()
    result = _evaluate(args.root, args.weights) if args.weights else evaluate(args.root)
    print(json.dumps(result, indent=2, allow_nan=False))
