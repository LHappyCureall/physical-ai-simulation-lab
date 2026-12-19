"""Post-study V32 sensitivity check on new layouts. Reuse Full's proposals."""
import numpy as np

from coupled_lab.planner import PROB
from implicit_lab.guard import _clearance
from implicit_lab.planner import _cvar
from . import planner
from .shoot import N


def penalty(paths, origin, layout):
    """Supplement the 20 mm slack with a buffer and reset-occupancy cost."""
    distance = np.linalg.norm(paths[..., 1:, :2]-origin[None, None, None, 1:, :2], axis=-1)
    tail = _cvar(distance.max((2, 3)), PROB)
    # A target that would overlap the initial footprint demands neighbor motion.
    # Evaluate the central hypothesis at each endpoint, holding neighbors fixed.
    central = paths[:, 0].reshape(-1, *origin.shape)
    gap = _clearance(origin, central, layout, endpoint_only=True).reshape(len(paths), -1)
    occupancy = np.maximum(.004-gap.min(1), 0.)
    return 2.4*np.maximum(tail-.010, 0.)+1.2*occupancy


def plan(observed, goal, remaining, models, inferred, mode, history):
    if mode not in ('joint', 'full', 'guard'):
        raise ValueError('Invalid comparison policy')
    out = planner.plan(observed, goal, remaining, models, inferred,
                       'full' if mode == 'guard' else mode, history)
    if mode != 'guard' or 'coupled' not in out:
        return out
    trace = out['coupled']
    paths = np.asarray(trace['paths'])
    extra = penalty(paths, history[0][0], inferred)
    objective = np.asarray(trace['objective_m'])+extra
    pick, base = int(objective.argmin()), int(objective[:N].argmin())
    trace.update(barrier_m=extra.tolist(), objective_m=objective.tolist(), selected=pick,
                 selected_paths=paths[pick].tolist())
    queue = np.asarray(trace['queues'][pick])
    models[2]['pending'] = ((queue[1].copy(), paths[pick, 0, 0, 0, 1]) if remaining == 2 else None)
    out['shooting'].update(initial_index=base, gain_mm=float(1000.*(objective[base]-objective[pick])))
    delta = paths[pick, :, 0, 0, :2]-paths[pick, 0, 0, 0, :2]
    out.update(commands=queue.tolist(), predicted=paths[pick, 0].tolist(),
               sigma_mm=float(1000.*np.sqrt(np.sum(delta**2, axis=-1) @ PROB)),
               cost_m=float(objective[pick]))
    return out
