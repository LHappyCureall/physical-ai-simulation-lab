"""Rerank V22 proposals using one recursive paddle rollout per distinct first push."""
from functools import partial

import numpy as np

from constrained_lab import planner as search
from object_lab.model import CENTER, WIDTH
from spatial_lab import planner as baseline
from spatial_lab.model import load, push
from .robot import MODES, V22_WEIGHTS


SHORTLIST = 4
WEIGHT = .25
LIMIT_M = .008


def load_models(path):
    # The V22 orient policy needs only its V21 graph checkpoint.
    return (load(V22_WEIGHTS), None), load(path)


def _predict(*args):
    from .paddle import predict
    return predict(*args)


def _shortlist(winner, cost, parent, queue, cmd):
    """Keep each first command's cheapest continuation, starting with the V22 choice."""
    first = cmd if queue.shape[1] == 0 else queue[parent, 0]
    selected = [int(winner)]
    used = {tuple(first[winner])}
    for j in np.argsort(cost, kind='stable'):
        key = tuple(first[j])
        if key not in used:
            used.add(key)
            selected.append(int(j))
            if len(selected) == SHORTLIST:
                break
    ids = np.asarray(selected)
    return ids, first[ids]


def _loss(start, aim, reference, endpoints):
    """Score just the immediately executable stroke, in metres."""
    now = np.broadcast_to(start, endpoints.shape)
    turn = baseline.turn_cost(reference, now, endpoints[:, None])[:, 0]
    miss = np.linalg.norm(endpoints[:, 0, :2]-aim, axis=-1)
    moved = np.linalg.norm(endpoints[:, 1:, :2]-now[:, 1:, :2], axis=-1).sum(-1)
    return miss+turn+.32*moved


def _rerank(chosen, costs, parent, queue, poses, cmd, nxt, rms, info, *,
            state, goal, remaining, layout, z, weights, mode, reference):
    ids, first = _shortlist(chosen[0], costs, parent, queue, cmd)
    proposed = nxt[ids] if remaining == 1 else poses[parent[ids], 0]
    states = np.repeat(state[None], len(ids), axis=0)
    prediction = np.asarray(_predict(states, first, layout, z, weights, mode), dtype=float)
    if (prediction.shape != states.shape or not np.isfinite(prediction).all()
            or not np.allclose(np.linalg.norm(prediction[..., 3:7], axis=-1), 1., atol=1.e-4)):
        raise ValueError('Invalid recursive endpoint pose')
    aim = state[0, :2]+(goal-state[0, :2])/remaining
    spatial = _loss(state, aim, reference, proposed)
    recursive = _loss(state, aim, reference, prediction)
    # Compare the models' relative preferences, canceling common endpoint bias.
    # A terminal miss has weight four in the parent planner. Its ranking can
    # change by at most 2 mm in equivalent one-step error relative to the leader.
    error = recursive-spatial
    delta = WEIGHT*np.clip(error-error[0], -LIMIT_M, LIMIT_M)
    adjusted = costs[ids]+(4. if remaining == 1 else 1.)*delta
    locked = bool(info.get('retained', False))
    index = 0 if locked else int(np.argmin(adjusted))
    logged = dict(mode=mode, selected=index, locked=locked, commands=first.tolist(),
                  endpoints=prediction.tolist(), proposal_cost_m=costs[ids].tolist(),
                  spatial_loss_m=spatial.tolist(), rollout_loss_m=recursive.tolist(),
                  adjusted_cost_m=adjusted.tolist())
    costs = costs.copy()
    costs[ids] = adjusted
    return ids[index:index+1], costs, dict(rerank=logged)


def plan(observed, goal, remaining, models, inferred, mode, history):
    """Probe once using V22, then rescore a bounded shortlist after each observation."""
    if (mode not in MODES or not np.isfinite(observed).all()
            or remaining not in (1, 2, 3) or len(history) != 3-remaining):
        raise ValueError('Invalid policy, observation or history')
    original, residual = models
    if mode == 'v22' or not history:
        return baseline.plan(observed, goal, remaining, original, inferred, 'orient', history)
    w = original[0]
    z, post = search.update(history, inferred, w)
    incumbent = None
    if remaining == 1:
        # Reconstruct the previous queue from information available at that time.
        prior = plan(history[-1][0], goal, 2, models, inferred, mode, history[:-1])
        if len(prior['commands']) == 2:
            incumbent = np.array(prior['commands'][1])
    reference = history[0][0][0, 3:7]
    rerank = partial(_rerank, state=observed, goal=goal, remaining=remaining,
                     layout=inferred, z=z, weights=residual, mode=mode, reference=reference)
    result = search.actions(observed, goal, remaining, w, inferred, z, post, 'guard', False, incumbent,
                            predictor=push, branch_cost=partial(baseline.turn_cost, reference),
                            rerank=rerank)
    mass, mu = CENTER+z[0, 0, :2]*WIDTH
    result.update(estimated_mass=float(mass), estimated_friction=float(mu), hypotheses=post.tolist())
    return result
