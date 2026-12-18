"""V26 finite-horizon MPC over a shared, discrete target-material posterior."""
from functools import partial

import numpy as np

from constrained_lab import planner as search
from object_lab.model import CENTER, WIDTH
from recursive_lab import planner as v24
from spatial_lab import planner as v22
from spatial_lab.model import push
from .robot import MODES


ALPHA = .80
# Both a 1.5-tile pilot and a one-tile bound left all development decisions
# unchanged. Reserve 6 mm within the 26 mm pitch for model mismatch. This
# 20 mm task budget is fixed before test and is not a certified safety margin.
LIMIT = .020
SHORTLIST = 12
GUARD_MARGIN = .006  # 1.5 mm terminal goal error at the final-stage weight of four.


def load_models(path):
    return v24.load_models(path)


def _cvar(values, posterior):
    """Upper-tail mean with fractional mass at the quantile, even for atoms."""
    order = np.argsort(-values, axis=-1, kind='stable')
    weights = posterior[order]
    before = np.cumsum(weights, axis=-1)-weights
    tail = np.minimum(weights, np.maximum(1.-ALPHA-before, 0.))
    return (tail*np.take_along_axis(values, order, axis=-1)).sum(-1)/(1.-ALPHA)


def _shortlist(winner, costs, parent, queue, cmd, nxt, origin):
    """Preserve the nominal leader, each beam parent and low-drift alternatives."""
    order = np.argsort(costs, kind='stable')
    drift = np.linalg.norm(nxt[:, 1:, :2]-origin[None, 1:, :2], axis=-1).max(1)
    ids = [int(winner)]
    if queue.shape[1]:
        for first in np.unique(parent):
            ids.append(int(order[parent[order] == first][0]))
    # Bias a few proposals toward small predicted displacement, without looking
    # outside a nominal cost margin equivalent to 10 mm of terminal goal error.
    near = order[costs[order] <= costs[order[0]]+.040]
    ids.extend(near[np.argsort(drift[near], kind='stable')[:3]].tolist())
    ids.extend(order[:SHORTLIST].tolist())
    ids = np.array(list(dict.fromkeys(ids))[:SHORTLIST])
    sequences = np.concatenate((queue[parent[ids]], cmd[ids, None]), axis=1)
    return ids, sequences


def _rollout(state, goal, origin, sequences, layout, z, weights):
    """Evaluate the same physical command queue in every material scenario."""
    count, horizon = sequences.shape[:2]
    grid = search.GRID
    batch = len(grid)*count
    beliefs = np.broadcast_to(z, (batch, len(layout), 8)).copy()
    beliefs[:, 0, :2] = np.tile(grid, (count, 1))
    now = np.repeat(state[None], batch, axis=0)
    losses = np.zeros(batch)
    drift = []
    for t in range(horizon):
        cmd = np.repeat(sequences[:, t], len(grid), axis=0)
        pred, _ = push(now, cmd, layout, weights, beliefs, branches=False)
        end = pred[:, -1]
        aim = state[0, :2]+(goal-state[0, :2])*(t+1)/horizon
        miss = np.linalg.norm(end[:, 0, :2]-aim, axis=-1)
        moved = np.linalg.norm(end[:, 1:, :2]-now[:, 1:, :2], axis=-1).sum(1)
        spin = v22.turn_cost(origin[0, 3:], now, end[:, None])[:, 0]
        losses += (4 if t == horizon-1 else 1)*(miss+spin)+.32*moved
        losses += .09*abs(cmd[:, 1]-now[:, 0, 1])+.05*abs(cmd[:, 3]-cmd[:, 1])
        drift.append(np.linalg.norm(end[:, 1:, :2]-origin[None, 1:, :2], axis=-1).max(1))
        now = end
    return losses.reshape(count, -1), np.stack(drift, -1).reshape(count, len(grid), horizon)


def _select(expected, risk, guarded, constrained):
    """Minimize expected cost among feasible plans or minimize risk on infeasibility."""
    eligible = np.flatnonzero(risk <= LIMIT) if constrained else np.arange(len(risk))
    if not len(eligible):
        # Lower expected cost breaks a tie at the minimum risk.
        return int(np.lexsort((expected, risk))[0]), True
    best = int(eligible[expected[eligible].argmin()])
    if guarded and 0 in eligible and expected[0] <= expected[best]+GUARD_MARGIN:
        best = 0
    return best, False


def _rerank(chosen, costs, parent, queue, poses, cmd, nxt, rms, info, *,
            state, goal, origin, layout, z, weights, posterior, mode):
    ids, seq = _shortlist(chosen[0], costs, parent, queue, cmd, nxt, origin)
    loss, drift = _rollout(state, goal, origin, seq, layout, z, weights)
    if not np.isfinite(loss).all() or not np.isfinite(drift).all():
        raise ValueError('Nonfinite scenario forecast')
    peak = drift.max(-1)
    expected = loss @ posterior
    risk = _cvar(peak, posterior)
    guarded = bool(info.get('retained'))
    plain, _ = _select(expected, risk, guarded, False)
    pick, fallback = _select(expected, risk, guarded, mode == 'risk')
    selected = ids[pick]
    # The nominal V22 proposal stays in slot zero. Track the actually executed
    # incumbent separately if the risk limit overrules the nominal guard.
    if 'retained' in info:
        info['retained'] = bool(selected == len(cmd)-1)
    record = dict(mode=mode, selected=pick, unconstrained=plain, fallback=fallback,
                  guarded=guarded, alpha=ALPHA, limit_m=LIMIT, queues=seq.tolist(),
                  nominal_cost_m=costs[ids].tolist(), expected_cost_m=expected.tolist(),
                  cvar_m=risk.tolist(), probability=((peak > LIMIT) @ posterior).tolist(),
                  next_cvar_m=_cvar(drift[:, :, 0], posterior).tolist(),
                  next_probability=((drift[:, :, 0] > LIMIT) @ posterior).tolist(),
                  selected_drift_m=drift[pick].tolist())
    updated = costs.copy()
    updated[ids] = expected
    return ids[pick:pick+1], updated, dict(mpc=record)


def plan(observed, goal, remaining, models, inferred, mode, history):
    if (mode not in MODES or not np.isfinite(observed).all()
            or remaining not in (1, 2, 3) or len(history) != 3-remaining):
        raise ValueError('Invalid V26 policy, observation or history')
    if mode in ('v22', 'v24') or not history:
        policy = 'residual' if mode == 'v24' else 'v22'
        return v24.plan(observed, goal, remaining, models, inferred, policy, history)
    w = models[0][0]
    z, posterior = search.update(history, inferred, w)
    incumbent = None
    if remaining == 1:
        earlier = plan(history[-1][0], goal, 2, models, inferred, mode, history[:-1])
        if len(earlier['commands']) == 2:
            incumbent = np.array(earlier['commands'][1])
    origin = history[0][0]
    rerank = partial(_rerank, state=observed, goal=goal, origin=origin, layout=inferred,
                     z=z, weights=w, posterior=posterior, mode=mode)
    result = search.actions(observed, goal, remaining, w, inferred, z, posterior, 'guard', False,
                            incumbent, predictor=push, branch_cost=partial(v22.turn_cost, origin[0, 3:]),
                            rerank=rerank)
    mass, mu = CENTER+z[0, 0, :2]*WIDTH
    result.update(estimated_mass=float(mass), estimated_friction=float(mu), hypotheses=posterior.tolist())
    return result
