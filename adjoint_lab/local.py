"""Independent local angular impulse and energy audit at recorded collision onsets."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from coupled_lab.engine import Engine
from implicit_lab.predict import inputs
from object_lab.diagnostics import paired
from object_lab.score import save
from pose_lab.audit import read
from recursive_lab.engine import mv, transform
from recursive_lab.local import STEPS, _windows
from recursive_lab.model import inputs as rigid, network
from recursive_lab.pack import WEIGHTS, _digest, load_weights
from .predict import METHODS, checkpoint


KEY = 'a29five'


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
        ticks = start[:, None]+np.arange(2*STEPS+1)
        truth = data['state'][world[:, None], ticks].astype(float)
    commands = force[world[:, None], ticks[:, :-1]].astype(float)
    return sha, event, truth, commands, layout, z[world]


def _reference(truth, inertia):
    # Exact velocity channels, never pose differences. The frozen probe gives
    # the same body-frame inertia for both paths, independent of query labels.
    R = Rotation.from_quat(truth[..., 3:7].reshape(-1, 4)).as_matrix()
    R = R.reshape(*truth.shape[:3], 3, 3)
    omega = truth[..., 10:13]
    L = (R@inertia[:, None]@R.swapaxes(-1, -2)@omega[..., None])[..., 0]
    return truth[..., :3], R, truth[..., 7:10], omega, L


def _trajectory(initial, shape, force, weights):
    """Supply the logged initial pose/twist once and advance without observation resets."""
    sim = Engine(initial[0].shape[1], 'cpu', torch.double)
    net = network(weights)
    state = initial
    states = [initial]
    for u in torch.as_tensor(force, dtype=torch.double).unbind(1):
        state = sim.step(state, u, shape, net, mode='adaptive')
        states.append(state)
    p, R, v, L = (torch.stack(series, dim=1) for series in zip(*states))
    omega = mv(transform(R, shape[-1][:, None]), L)
    return tuple(t.numpy() for t in (p, R, v, omega, L))


def _balance(path, force, mass):
    """Signed mechanical energy change less drive work in J, per scene and interval."""
    p, _, v, omega, L = path
    m = mass[:, None, :, None]
    kinetic = .5*(m*v**2+omega*L).sum((2, 3))
    potential = (9.81*m[..., 0]*p[..., 2]).sum(2)
    work = (force*np.diff(p, axis=1)).sum((2, 3))
    return np.diff(kinetic+potential, axis=1)-work


def _work_report(balance):
    positive = np.maximum(balance, 0.)
    return dict(mean_signed_J=float(balance.mean()),
                mean_positive_J=float(positive.mean()),
                positive_J_by_step=positive.mean(0).tolist(),
                sum_positive_J_per_window=float(positive.sum(1).mean()),
                net_positive_J_per_window=float(np.maximum(balance.sum(1), 0.).mean()),
                steps_over_1mJ=int((balance > .001).sum()),
                windows_over_1mJ=int((balance.sum(1) > .001).sum()))


def _errors(pred, label):
    # Both paths include t=0. The comparison is the net change of spin angular
    # momentum about each body's own COM, including damping and contact torques.
    def norm(x):
        return np.linalg.norm(x, axis=-1).mean(-1)

    p, R, _, omega, L = pred
    x, Q, _, spin, measured = label
    relative = R[:, 1:]@Q[:, 1:].swapaxes(-1, -2)
    angle = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()
    diff = L-measured
    return dict(xyz_mm=1000*norm(p[:, 1:]-x[:, 1:]),
                angle_deg=np.rad2deg(angle.reshape(*relative.shape[:-2])).mean(-1),
                spin_rad_s=norm(omega[:, 1:]-spin[:, 1:]),
                impulse_Nms=norm(diff[:, 1:]-diff[:, :1]),
                step_impulse_Nms=norm(np.diff(diff, axis=1)))


def _summary(errors, work, reference, where):
    fields = {k: value[where] for k, value in errors.items()}
    row = {f'step_{k}': {name: float(value[:, k-1].mean()) for name, value in fields.items()}
           for k in (1, 2, 3, 6, 12)}
    row['mean_step_impulse_Nms'] = float(fields['step_impulse_Nms'].mean())
    row['impulse_Nms_by_step'] = fields['impulse_Nms'].mean(0).tolist()
    row['work'] = _work_report(work[where])
    row['work']['signed_mae_J'] = float(np.abs((work-reference)[where]).mean())
    row['work']['net_mae_J_per_window'] = float(np.abs((work-reference)[where].sum(1)).mean())
    return row


def _by_world(errors, work, reference):
    fields = {k: v[:, -1] for k, v in errors.items() if k != 'step_impulse_Nms'}
    fields.update(mean_step_impulse_Nms=errors['step_impulse_Nms'].mean(1),
                  work_signed_mae_J=np.abs(work-reference).mean(1),
                  work_positive_J=np.maximum(work, 0.).mean(1))
    # The two ordinal impacts of a world are not independent resampling units.
    return {k: v.reshape(-1, 2).mean(1) for k, v in fields.items()}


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
        path_data = _trajectory(initial, shape, force, load_weights(path))
        errors = _errors(path_data, sampled)
        work = _balance(path_data, force, mass)
        report = _summary(errors, work, label, slice(None))
        report['impacts'] = {str(k): _summary(errors, work, label, event == k) for k in (1, 2)}
        methods[name] = report
        worlds[name] = _by_world(errors, work, label)
    comparisons = {a+'_vs_full': {k: paired(x, worlds['full'][k]) for k, x in worlds[a].items()}
                   for a in ('v27', 'control')}
    return dict(split=KEY, source_sha256=sha, encoder_sha256=_digest(WEIGHTS), weights=hashes,
                worlds=48, windows=len(event), first=int((event == 1).sum()), second=int((event == 2).sum()),
                steps=STEPS, dt=1/60,
                selection='First two scene pair impulses above 0.001 N s separated by 12 quiet 120 Hz ticks.',
                initialization='Measured state at t-2 only. Steps 1, 2, 12 end at t, t+2, t+22. No resets.',
                impulse='Norm of error in world-frame COM spin angular impulse from window start. '
                        'Integrated L vs recorded R I R^T omega using the same probe-inferred inertia.',
                energy='Scene delta kinetic plus gravity potential minus COM drive work. '
                       'Reference sums two 120 Hz balances before the hinge. Predictions use mean force at 60 Hz.',
                bootstrap='Left minus full. Average the two onsets in each world before paired resampling.',
                reference_work=_work_report(label), reference_work_60hz=_work_report(coarse),
                reference_quadrature_mae_J=float(np.abs(label-coarse).mean()),
                methods=methods, paired=comparisons)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    save(args.root/'scores/local.json', evaluate(args.root))
