"""V33 matched 200 and 400 ms impact windows and direct spin/energy diagnostics."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from adjoint_lab.local import _balance, _by_world, _errors, _reference, _summary, _trajectory, _work_report
from implicit_lab.predict import inputs
from object_lab.diagnostics import paired
from object_lab.score import save
from pose_lab.audit import read
from recursive_lab.local import _windows
from recursive_lab.model import inputs as rigid
from recursive_lab.pack import WEIGHTS, _digest
from .predict import METHODS, checkpoint, weights


KEY = 'f33five'
STEPS = 24


def _sample(root):
    src = root/'data'
    path = src/f'{KEY}.npz'
    sha = _digest(path)
    manifest = read(src/'manifest.json')
    if sha != manifest['files'][path.name]['sha256'] or manifest['physics_hz'] != 120:
        raise ValueError('Unexpected recording or sampling rate')
    _, force, layout, _, z = inputs(root, KEY)
    with np.load(path, allow_pickle=False) as data:
        world, start, event = _windows(data['pair'])
        if not (np.array_equal(world, np.arange(48).repeat(2)) and
                np.array_equal(event, np.tile([1, 2], 48))):
            raise ValueError('Expected two complete impacts for each of 48 worlds')
        if np.any(start+2*STEPS >= data['state'].shape[1]):
            raise ValueError('Incomplete 400 ms window')
        ticks = start[:, None]+np.arange(2*STEPS+1)
        truth = data['state'][world[:, None], ticks].astype(float)
    commands = force[world[:, None], ticks[:, :-1]].astype(float)
    return sha, event, truth, commands, layout, z[world]


def _drift(predicted, reference):
    """World-frame integrated spin discrepancy, trapezoidal 60 Hz rule as in training."""
    d = predicted-reference
    cumulative = np.cumsum((d[:, 1:]+d[:, :-1])/120., axis=1)
    return np.linalg.norm(cumulative, axis=-1).mean(-1)


def _report(errors, work, label, cohort):
    row = _summary(errors, work, label, cohort)
    row['step_24'] = {k: float(v[cohort, -1].mean()) for k, v in errors.items()}
    return row


@torch.no_grad()
def evaluate(root):
    root = Path(root)
    torch.set_num_threads(1)
    sha, event, truth, commands, layout, z = _sample(root)
    initial, shape = rigid(truth[:, 0], layout, z)
    mass, inertia = shape[2][..., 0].numpy(), shape[-2].numpy()
    reference = _reference(truth, inertia)
    sampled = tuple(x[:, ::2] for x in reference)
    # Form the signed 120 Hz budgets first. Combine adjacent source intervals
    # before taking positive parts so the comparison has a common resolution.
    work120 = _balance(reference, commands, mass)
    label = work120.reshape(len(truth), STEPS, 2).sum(2)
    force = .5*(commands[:, ::2]+commands[:, 1::2])
    coarse = _balance(sampled, force, mass)
    methods, worlds, hashes = {}, {}, {}
    for name in METHODS:
        path = checkpoint(root, name)
        hashes[name] = _digest(path)
        path_data = _trajectory(initial, shape, force, weights(root, name))
        errors = _errors(path_data, sampled)
        errors['drift_rad'] = _drift(path_data[3], sampled[3])
        work = _balance(path_data, force, mass)
        report = _report(errors, work, label, slice(None))
        report['impacts'] = {str(k): _report(errors, work, label, event == k) for k in (1, 2)}
        methods[name] = report
        worlds[name] = _by_world(errors, work, label)
        worlds[name].update({'step_12_'+k: v[:, 11].reshape(-1, 2).mean(1)
                             for k, v in errors.items()})
    comparisons = {a+'_vs_full': {k: paired(x, worlds['full'][k]) for k, x in worlds[a].items()}
                   for a in ('v31', 'control')}
    return dict(split=KEY, source_sha256=sha, encoder_sha256=_digest(WEIGHTS), weights=hashes,
                drift='Norm of integrated world-frame angular velocity discrepancy, trapezoidal 60 Hz.',
                worlds=48, windows=len(event), first=int((event == 1).sum()), second=int((event == 2).sum()),
                steps=STEPS, dt=1/60,
                selection='First two scene pair impulses above 0.001 N s separated by 12 quiet 120 Hz ticks.',
                initialization='Measured state at t-2 only. Steps 1, 2, 12, 24 end at t, t+2, t+22, t+46. No resets.',
                impulse='Norm of error in world-frame COM spin angular impulse from window start. '
                        'Integrated L vs recorded R I R^T omega using the same probe-inferred inertia.',
                energy='Scene delta kinetic plus gravity potential minus COM drive work. '
                       'Reference sums two 120 Hz balances before the hinge. Predictions use mean force at 60 Hz.',
                bootstrap='Left minus full. Average both impacts per world. Endpoint at 400 ms unless marked step_12.',
                reference_work=_work_report(label), reference_work_60hz=_work_report(coarse),
                reference_quadrature_mae_J=float(np.abs(label-coarse).mean()),
                methods=methods, paired=comparisons)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    save(args.root/'scores/local.json', evaluate(args.root))
