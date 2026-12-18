"""V25 local impact replay with the same measured initial states for every solver.

For an impact reported on 120 Hz transition t -> t+1, initialize at t-2
once. The first 60 Hz step ends at t, the second at t+2, and the last at
t+22. Only the commanded forces are supplied after initialization.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from object_lab.model import free_sensor, identify
from pose_lab.score import distance
from recursive_lab.local import STEPS, _windows
from recursive_lab.pack import WEIGHTS, _digest, load_weights
from unified_lab.shapes import catalog, offsets


MODES = ('explicit', 'unscaled', 'fixed', 'adaptive', 'tight', 'fine')
MATCHED = ('unscaled', 'fixed')
SPLIT = 'i25five'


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
        target = states[world[:, None], start[:, None]+np.arange(2, 2*STEPS+1, 2), :, :7]
    return digest, world, event, initial, commands, layout, code, target


def _info(info, intervals, mode):
    if mode == 'explicit':
        return {}
    keys = ('steps', 'refined', 'solves', 'unconverged', 'pair_points', 'multi_pairs')
    out = {k: int(info[k]) for k in keys}
    for key in ('residual_mean', 'initial_mean'):
        out[key] = float(info[key])
        if not np.isfinite(out[key]) or out[key] < 0:
            raise ValueError(f'Invalid {mode} solver residual')
    if (out['steps'] != intervals or not 0 <= out['refined'] <= intervals
            or out['solves'] != intervals+out['refined']
            or not 0 <= out['unconverged'] <= out['solves']):
        raise ValueError(f'Inconsistent {mode} step counts')
    return out


def _summary(xyz, ang, take):
    return {f'step_{step}': dict(xyz_mm=float(xyz[take, step-1].mean()),
                                 angle_deg=float(ang[take, step-1].mean()))
            for step in (1, 2, STEPS)}


def _compare(rollout, initial, commands, layout, code, truth, event, weights):
    methods, first_step_solver = {}, {}
    for mode in MODES:
        pred, info = rollout(initial.copy(), commands.copy(), layout, weights, code.copy(), mode,
                             stride=2, stats=True)
        if pred.shape != truth.shape or not np.isfinite(pred).all():
            raise ValueError(f'Invalid {mode} trajectory')
        xyz, ang = distance(pred, truth)
        result = _summary(xyz, ang, slice(None))
        result['impacts'] = {str(k): _summary(xyz, ang, event == k)
                             for k in (1, 2) if (event == k).any()}
        result['solver'] = _info(info, len(initial)*STEPS, mode)
        methods[mode] = result
        if mode in MATCHED:
            # Later solves have mode-specific states. For the controlled
            # preconditioner comparison the first state alone is identical.
            one, diagnostics = rollout(initial.copy(), commands[:, :2].copy(), layout, weights,
                                       code.copy(), mode, stride=2, stats=True)
            if one.shape != pred[:, :1].shape:
                raise ValueError('Expected one 60 Hz endpoint')
            dx, da = distance(one, pred[:, :1])
            if not (dx.max() < 1.e-4 and da.max() < 1.e-4):
                raise ValueError('First prediction changed when truncating the command stream')
            first_step_solver[mode] = _info(diagnostics, len(initial), mode)
    return methods, first_step_solver


@torch.no_grad()
def evaluate(root):
    from .model import rollout
    torch.set_num_threads(1)
    root = Path(root)
    checkpoint = root/'model/weights.npz'
    digest, world, event, initial, commands, layout, code, truth = _sample(root/'data')
    methods, first = _compare(rollout, initial, commands, layout, code, truth, event, load_weights(checkpoint))
    return dict(split=SPLIT, source_sha256=digest, model_sha256=_digest(checkpoint),
                encoder_sha256=_digest(WEIGHTS), worlds=int(len(np.unique(world))), windows=len(event),
                first=int((event == 1).sum()), second=int((event == 2).sum()),
                selection='First two scene pair impulses >0.001 N s separated by 12 quiet ticks.',
                initialization='Measured pose and twist at t-2 only. V21 probe estimates for properties.',
                timing='Steps 1, 2 and 12 end at t, t+2 and t+22 in 120 Hz source ticks.',
                residual='Mass-scaled stationarity in sqrt(J). Unconverged if final/max(initial,1e-6) > 0.01.',
                load_threshold_Ns=1.e-7, first_step_solver=first, methods=methods)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(evaluate(parser.parse_args().root), indent=2, allow_nan=False))
