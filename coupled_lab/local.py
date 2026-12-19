"""V27 local collision accuracy and matched-state solver diagnostics.

The 200 ms trajectories use one measured initial state at t-2. The two
single-step checks start separately at t-2 and t. Neither result feeds back
into a trajectory. Transition t -> t+1 is the recorded 120 Hz impact.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from implicit_lab.local import _summary, _info as base_info
from object_lab.model import free_sensor, identify
from pose_lab.score import distance
from recursive_lab.local import STEPS, _windows
from recursive_lab.pack import WEIGHTS, _digest, load_weights
from unified_lab.shapes import catalog, offsets
from .model import V25, rollout


MODES = ('v25', 'scalar', 'block', 'adaptive', 'tight', 'analytic', 'control')
SPLIT = 'i27five'


def _sample(src):
    path = src/f'{SPLIT}.npz'
    manifest = json.loads((src/'manifest.json').read_text(encoding='utf8'))
    digest = _digest(path)
    if digest != manifest['files'][path.name]['sha256']:
        raise ValueError('Recording checksum mismatch')
    with np.load(path, allow_pickle=False) as z:
        world, start, event = _windows(z['pair'])
        ids = z['ids']
        if not np.all(ids == ids[0]):
            raise ValueError('Expected shared evaluation shapes')
        layout = tuple(offsets(catalog()[i]) for i in ids[0])
        features = free_sensor(z['probe_state'], z['probe_force'])
        code = identify(features, load_weights(WEIGHTS), len(layout))[world]
        commands = z['force'][world[:, None], start[:, None]+np.arange(2*STEPS)]
        states = z['state']
        initial = states[world, start]
        impact = states[world, start+2]
        truth = states[world[:, None], start[:, None]+np.arange(2, 2*STEPS+1, 2), :, :7]
    return digest, world, event, initial, impact, commands, layout, code, truth


def _info(info, intervals, mode):
    out = base_info(info, intervals, mode)
    for field in ('loose', 'outer', 'inner'):
        out[field] = int(info[field])
    solves = out['solves']
    if out['refined'] or not out['unconverged'] <= out['loose'] <= solves:
        raise ValueError(f'Invalid {mode} convergence counts')
    if mode in ('scalar', 'block', 'v25', 'tight'):
        expected = (7*solves, 70*solves) if mode == 'tight' else (3*solves, 15*solves)
        if (out['outer'], out['inner']) != expected:
            raise ValueError(f'Invalid {mode} fixed budget')
    elif not (0 <= out['outer'] <= 5*solves and out['outer'] <= out['inner'] <= 6*out['outer']):
        raise ValueError(f'Invalid {mode} adaptive budget')
    return out


def _compare(rollout, event, initial, impact, commands, layout, code, truth, model, control):
    methods, first, hit, errors = {}, {}, {}, {}
    for name in MODES:
        mode = 'adaptive' if name == 'control' else name
        weights = control if name == 'control' else model

        def run(s, f):
            pred, info = rollout(s.copy(), f.copy(), layout, weights, code.copy(), mode,
                                 stride=2, stats=True)
            count = f.shape[1]//2
            if pred.shape != (len(s), count, len(layout), 7) or not np.isfinite(pred).all():
                raise ValueError(f'Invalid {name} trajectory')
            return pred, _info(info, len(s)*count, name)

        pred, info = run(initial, commands)
        xyz, ang = distance(pred, truth)
        result = _summary(xyz, ang, slice(None))
        result['impacts'] = {str(k): _summary(xyz, ang, event == k)
                             for k in (1, 2) if (event == k).any()}
        result['solver'] = info
        methods[name] = result

        # Confirm that the first recursive prediction is causal.
        one, first[name] = run(initial, commands[:, :2])
        dx, da = distance(one, pred[:, :1])
        if not (dx.max() < 1.e-4 and da.max() < 1.e-4):
            raise ValueError('First prediction changed when truncating the command stream')

        # Restart at the common measured pre-impact state, including twist.
        # This result is scored separately from the recursive step_2 error.
        contact, hit[name] = run(impact, commands[:, 2:4])
        dx, da = distance(contact, truth[:, 1:2])
        errors[name] = dict(xyz_mm=float(dx.mean()), angle_deg=float(da.mean()))
    return dict(methods=methods, first_step_solver=first, impact_step_solver=hit,
                impact_step_error=errors)


@torch.no_grad()
def evaluate(root):
    torch.set_num_threads(1)
    root = Path(root)
    model, control = (root/key/'weights.npz' for key in ('model', 'control'))
    digest, world, event, *data = _sample(root/'data')
    if not (np.array_equal(world, np.arange(48).repeat(2)) and
            np.array_equal(event, np.tile([1, 2], 48))):
        raise ValueError('Expected two complete impacts in each of 48 worlds')
    comparison = _compare(rollout, event, *data, load_weights(model), load_weights(control))
    return dict(split=SPLIT, source_sha256=digest, model_sha256=_digest(model),
                control_sha256=_digest(control), v25_sha256=_digest(V25),
                encoder_sha256=_digest(WEIGHTS), worlds=int(len(np.unique(world))), windows=len(event),
                first=int((event == 1).sum()), second=int((event == 2).sum()),
                selection='First two scene pair impulses >0.001 N s separated by 12 quiet ticks.',
                initialization='Measured pose and twist at t-2 only. V21 probe estimates for properties.',
                timing='Steps 1, 2 and 12 end at t, t+2 and t+22 in 120 Hz source ticks.',
                matched='Independent one-step starts at recorded t-2 and t, ending at t and t+2.',
                residual='Stationarity in sqrt(J). Final/max(initial,1e-6) > 0.01 is unconverged, > 0.001 is loose.',
                counts='Logical Newton and total CG iterations across accepted physical substeps.',
                load_threshold_Ns=1.e-7, **comparison)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(evaluate(parser.parse_args().root), indent=2, allow_nan=False))
