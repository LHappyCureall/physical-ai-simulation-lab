"""Exploratory V26 intervention on top of the nominal risk policy."""
import numpy as np
from scipy.spatial.transform import Rotation

from object_lab.planner import allowed
from pose_lab.geometry import CELL
from . import planner
from .guard_robot import MODES
from .planner import load_models, LIMIT


def _clearance(observed, endpoints, layout, *, endpoint_only=False):
    """Signed SAT separation in the tabletop plane at nine interpolated target poses.

    Hold neighbors at their current observed locations. Rotating each square tile
    separately preserves holes in nonconvex footprints. This is a sampled screen,
    not a continuous collision guarantee.
    """
    t = np.linspace(0., 1., 9)[None, :, None]
    if endpoint_only:
        t = t[:, -1:]
    q0 = observed[0, 3:]
    q1 = endpoints[:, 0, 3:]
    q1 = np.where((q1@q0 < 0)[:, None], -q1, q1)
    q = q0+(q1[:, None]-q0)*t
    rot = Rotation.from_quat(q.reshape(-1, 4)).as_matrix()[:, :2, :2]
    pos = observed[0, :2]+(endpoints[:, None, 0, :2]-observed[0, :2])*t
    centers = pos.reshape(-1, 1, 2)+layout[0]@rot.transpose(0, 2, 1)
    gaps = []
    for i in range(1, len(layout)):
        basis = Rotation.from_quat(observed[i, 3:]).as_matrix()[:2, :2]
        other = observed[i, :2]+layout[i]@basis.T
        axes = np.concatenate((rot, np.broadcast_to(basis, rot.shape)), axis=2)
        radii = .5*CELL*(abs(rot.transpose(0, 2, 1)@axes).sum(1)+abs(basis.T@axes).sum(1))
        diff = centers[:, :, None, :]-other[None, None]
        projected = abs(np.einsum('bijk,bkl->bijl', diff, axes))
        gap = (projected-radii[:, None, None]).max(-1).min((1, 2))
        gaps.append(gap.reshape(len(endpoints), -1).min(1))
    return np.stack(gaps, axis=1)


def _options(cmd, observed):
    """Preserve the proposed segment, plus slower prefixes ending nearer the rear face."""
    commands = [cmd.copy()]
    for end in (.004, -.004, -.012, -.020, -.026, -.032, -.038):
        x = observed[0, 0]+end
        if not cmd[0]+.025 < x < cmd[2]-.002:
            continue
        fraction = (x-cmd[0])/(cmd[2]-cmd[0])
        p = cmd.copy()
        p[2:4] = cmd[:2]+fraction*(cmd[2:4]-cmd[:2])
        p[4] = max(.46, cmd[4])
        commands.append(p)
    options = np.stack(commands)
    return options[allowed(options)]


def plan(observed, goal, remaining, models, inferred, mode, history):
    if mode not in MODES:
        raise ValueError(mode)
    nominal = planner.plan(observed, goal, remaining, models, inferred,
                           'risk' if mode == 'guard' else mode, history)
    if mode != 'guard' or not history or not nominal['commands']:
        return nominal
    origin = history[0][0]
    w = models[0][0]
    z, _ = planner.search.update(history, inferred, w)
    commands = _options(np.asarray(nominal['commands'][0]), observed)
    states = np.repeat(observed[None], len(commands), axis=0)
    pred, extra = planner.push(states, commands, inferred, w, z)
    end = pred[:, -1]
    drift = np.linalg.norm(observed[1:, :2]-origin[1:, :2], axis=1)
    remaining_drift = LIMIT-drift
    gap = _clearance(observed, end, inferred)
    projected = np.linalg.norm(end[:, 1:, :2]-origin[None, 1:, :2], axis=-1)
    progress = np.linalg.norm(observed[0, :2]-goal)-np.linalg.norm(end[:, 0, :2]-goal, axis=-1)
    # Reserve 4 mm against the observed displacement budget. At reset the
    # separation test requires non-overlap. Tighten as a neighbor moves.
    good = ((remaining_drift >= .004).all() & (projected <= LIMIT-.004).all(1)
            & (gap >= .006-.30*remaining_drift).all(1) & (progress > .002))
    candidates = np.flatnonzero(good)
    chosen = int(candidates[0]) if len(candidates) else -1
    screen = dict(commands=commands.tolist(), drift_m=drift.tolist(), gap_m=gap.tolist(),
                  projected_m=projected.tolist(), progress_m=progress.tolist(),
                  accepted=good.tolist(), selected=chosen)
    output = {key: nominal[key] for key in ('estimated_mass', 'estimated_friction', 'hypotheses')}
    output.update(screen=screen, evaluated=nominal['evaluated']+len(commands))
    if chosen < 0:
        return dict(commands=[], reason='no admissible stroke prefix', **output)
    return dict(commands=[commands[chosen].tolist()], predicted=[end[chosen].tolist()],
                cost_m=float(np.linalg.norm(end[chosen, 0, :2]-goal)),
                sigma_mm=float(1000*extra['rms'][chosen, -1, 0]), **output)
