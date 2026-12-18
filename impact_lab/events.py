"""V13 scoring labels inferred from reference motion and applied forces.

Each boolean marks a tick t from state[t] to state[t+1]. Counts therefore
refer to ticks, even when multiple contacts start in the same interval.
These are conservative proxies. A swept collision starting outside the
contact margin or simultaneous impulses that cancel can be missed.
"""
import numpy as np

from .protocol import DRAG, HZ


MIN_IMPULSE = .001  # N s, per body along the separation normal
MAX_GAP = .00101  # two 0.5 mm contact offsets plus 10 micrometres of tolerance
CHAIN_TICKS = round(.4 * HZ)
JOINT_TICKS = round(.25 * HZ)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _onsets(state, attrs, actions, i, j):
    mass = attrs[:, None, :, 0:1]
    free = (state[:, :-1, :, 2:] + actions / (HZ * mass)) * (1 - DRAG / HZ)
    impulse = mass * (state[:, 1:, :, 2:] - free)
    # Only gather geometry for pairs with a detectable change on both bodies.
    moving = _dot(impulse, impulse) > MIN_IMPULSE**2
    w, t, p = np.nonzero(moving[..., i] & moving[..., j])
    a, b = i[p], j[p]
    delta = state[w, t, b, :2] - state[w, t, a, :2]
    distance = np.sqrt(_dot(delta, delta))
    near = distance <= attrs[w, a, 1] + attrs[w, b, 1] + MAX_GAP
    limit = distance * MIN_IMPULSE
    hit = (near & (_dot(impulse[w, t, a], delta) < -limit)
           & (_dot(impulse[w, t, b], delta) > limit))
    active = np.zeros((*actions.shape[:2], len(i)), dtype=bool)
    active[w[hit], t[hit], p[hit]] = True
    starts = active.copy()
    starts[:, 1:] &= ~active[:, :-1]
    return starts


def _reversals(actions):
    """Adjacent nonzero antiparallel commands on the same body, within roundoff."""
    a, b = actions[:, :-1], actions[:, 1:]
    dot = _dot(a, b)
    flip = np.zeros(actions.shape[:-1], dtype=bool)
    cross = a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]
    flip[:, 1:] = (dot < 0) & (abs(cross) <= -1e-6 * dot)
    return flip


def _chains(starts, flip, i, j):
    """Link distinct pairs sharing a body, using strictly earlier onsets."""
    ids = np.arange(flip.shape[2])
    members = (i[:, None] == ids) | (j[:, None] == ids)
    shared = members @ members.T
    np.fill_diagonal(shared, False)
    ticks = np.arange(starts.shape[1], dtype=np.int32)[None, :, None]
    last_hit = np.maximum.accumulate(np.where(starts, ticks, -CHAIN_TICKS-1), axis=1)
    last_flip = np.maximum.accumulate(np.where(flip, ticks, -JOINT_TICKS-1), axis=1)

    w, t, current = np.nonzero(starts[:, 1:])
    t += 1
    recent = last_hit[w, t-1] >= t[:, None] - CHAIN_TICKS
    row, prior = np.nonzero(shared[current] & recent)
    w, t = w[row], t[row]
    involved = members[current[row]] | members[prior]
    reversed_body = last_flip[w, t] >= t[:, None] - JOINT_TICKS
    both = (involved & reversed_body).any(axis=1)
    chain = np.zeros(starts.shape[:2], dtype=bool)
    joint = np.zeros_like(chain)
    chain[w, t] = True
    joint[w[both], t[both]] = True
    return chain, joint


def event_masks(state, attrs, actions):
    """Return [world, tick] masks for pair onsets, chains, reversals and joint events.

    A chain completes on the second pair onset 1–48 ticks after the first.
    A joint event requires a reversal on any of those three bodies 0–30
    ticks before completion, including a reversal on the completion tick.
    """
    if actions.ndim != 4 or actions.shape[-1] != 2:
        raise ValueError("Expected XY forces by world, tick and body")
    worlds, ticks, bodies, _ = actions.shape
    if state.shape != (worlds, ticks+1, bodies, 4) or attrs.shape != (worlds, bodies, 3):
        raise ValueError("Inconsistent state, attrs and actions")
    if not all(np.isfinite(a).all() for a in (state, attrs, actions)) or (attrs[..., :2] <= 0).any():
        raise ValueError("Expected finite input and positive masses and radii")
    i, j = np.triu_indices(bodies, k=1)
    starts = _onsets(state, attrs, actions, i, j)
    flip = _reversals(actions)
    chain, joint = _chains(starts, flip, i, j)
    return dict(pair=starts.any(axis=2), chain=chain, reversal=flip.any(axis=2), joint=joint)
