"""V134. Generate a lateral alternative before nominal and material verification."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from reach_lab import contact
from .branches import variant

ROOT = Path(__file__).resolve().parents[1]/'reference/pivot/learning'
MODEL = ROOT/'weights.npz'
OFFSETS = np.array([0., -4., 4.])
PRIOR = np.array([.50, .25, .25])
LIMIT = 3
N_FEATURES = 8
ODD = 4


def context(state, origin, goal, mu, commands):
    """Express target, start, line error and nearby bodies in each command's frame."""
    x = state[0, :2]
    d = commands[:, 2:4] - commands[:, :2]
    travel = np.linalg.norm(d, axis=1)
    if not np.isfinite(travel).all() or (travel <= .001).any():
        raise ValueError('Invalid push direction')
    forward = d/travel[:, None]
    left = forward[:, ::-1]*[-1., 1.]
    across = left@(goal-x)
    lever = ((commands[:, :2]-x)*left).sum(1)
    neighbors = state[1:, :2]-x
    # Closer pieces contribute more to the direction of clutter.
    clutter = neighbors.T@np.exp(-np.square(neighbors/.100).sum(1))
    z = np.column_stack((np.tanh(across/.016), np.tanh(lever/.016),
                         np.tanh((left@clutter)/.050), np.tanh((left@(x-origin[0,:2]))/.035),
                         np.ones(len(left)), np.tanh((travel-.065)/.045),
                         np.full(len(left), np.tanh((mu-.33)/.12)), np.tanh(abs(across)/.016)))
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite V134 actor observation')
    return z


def design(features):
    # Under mirror reflection the first four coordinates change sign.
    side = features.copy()
    side[:, :ODD] *= -1
    return np.stack((np.zeros_like(features), side, features), axis=1)


def policy(w, x):
    z = x@w + np.log(PRIOR)
    mass = np.exp(z-z.max(axis=1, keepdims=True))
    return mass/mass.sum(axis=1, keepdims=True)


def support(contexts, bank):
    return np.sqrt(np.min(np.square(contexts[:, None]-bank).sum(axis=-1), axis=1))


def choose(net, features, *, alternative=False):
    prob = policy(net['weights'], design(features))
    # Every original is already in the shortlist. For an addition compare only lateral shifts.
    pick = 1+prob[:,1:].argmax(1) if alternative else prob.argmax(1)
    radius = support(features, net['bank'])
    # Stay with the inherited contacts on unsupported or symmetric observations.
    pick[(radius>net['radius']) | (abs(prob[:, 1]-prob[:, 2])<.03)] = 0
    return pick, prob, radius


@lru_cache(maxsize=2)
def load(path=MODEL):
    with np.load(path, allow_pickle=False) as f:
        w, bank = f['weights'], f['bank']
        radius = float(f['radius'])
        if (w.shape!=(N_FEATURES,) or bank.ndim!=2 or bank.shape[1]!=N_FEATURES or not len(bank)
                or not np.isfinite(w).all() or not np.isfinite(bank).all()
                or not 0.<radius<=2. or not np.array_equal(f['offsets'],OFFSETS)
                or not np.array_equal(f['prior'],PRIOR)):
            raise ValueError('Bad actor weights or intervention support')
    return dict(weights=w, bank=bank, radius=radius)


def trace(disabled):
    return dict(disabled=bool(disabled), parents=[], commands=[], indices=[], left_mm=[],
                probabilities=[], distances=[], eligible=0, shifts=0, screened=0)


def propose(net, state, origin, goal, mu, geometry, moves, bodies, scores, info):
    """Only supplement retained target commands. Existing multiple-lane checks still apply."""
    ids = np.flatnonzero(bodies==0)
    if not len(ids) or np.linalg.norm(state[1:,:2]-origin[1:,:2],axis=1).max()>=.018:
        return
    info['eligible'] = len(ids)
    pick, prob, distances = choose(net, context(state,origin,goal,mu,moves[ids]), alternative=True)
    apply = np.flatnonzero(pick)
    if not len(apply):
        return
    info['shifts'] = len(apply)
    # Prefer the GPU shortlist's lowest scores, with at most 2 mm of proposal preference.
    # This preference affects which alternatives we add, never the verified objective.
    margin = abs(prob[apply,1]-prob[apply,2])
    priority = scores[ids[apply]]-2.*margin
    apply = apply[np.argsort(priority,kind='stable')]
    commands = np.array([variant(moves[ids[j]], OFFSETS[pick[j]]) for j in apply])
    safe = contact.screen(geometry,commands)
    info['screened'] = int(safe.sum())
    known = set(map(tuple, moves))
    for j,u in zip(apply[safe],commands[safe],strict=True):
        if tuple(u) in known:
            continue
        known.add(tuple(u))
        info['indices'].append(int(ids[j]))
        info['parents'].append(moves[ids[j]].tolist())
        info['commands'].append(u.tolist())
        info['left_mm'].append(float(OFFSETS[pick[j]]))
        info['probabilities'].append(prob[j].tolist())
        info['distances'].append(float(distances[j]))
        if len(info['commands'])>=LIMIT:
            break


class Strategy:
    """Mixin for the inherited primary search, excluding the short-contact retry."""
    def initial(self,geometry,cache,cap):
        moves,bodies = super().initial(geometry,cache,cap)
        self.actor134 = trace(cache['disable134'])
        if len(moves) and self.remaining==3 and not self.actor134['disabled']:
            scores = np.asarray(self.record['scores_mm'])[self.record['indices']]
            if scores.shape!=(len(moves),) or not np.isfinite(scores).all():
                raise ValueError('Invalid inherited screen order')
            propose(cache['actor134'], self.state, self.origin, self.goal, self.mu,
                    geometry, moves, bodies, scores, self.actor134)
            if extra := self.actor134['commands']:
                return np.vstack((moves,extra)),np.r_[bodies,np.zeros(len(extra),dtype=int)]
        return moves,bodies

    def settings(self):
        return dict(**super().settings(),actor134=self.actor134)
