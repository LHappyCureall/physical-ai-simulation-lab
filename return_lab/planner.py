"""V48 contact tree with a finite-horizon inverse reachability cost and online grip estimate."""
import numpy as np

from passage_lab import planner as base
from reach_lab import contact, planner as reach
from sequence_lab import actions
from . import backward, learn, servo
from .robot import EXECUTED, MODEL, POLICY

warmup = base.warmup


def load_models(path=MODEL):
    models = base.load_models(POLICY)
    models[2].update(branch=learn.load(path), executed=learn.load(EXECUTED))
    return models


def spread(items, n):
    if len(items) <= n:
        return items
    return items[np.linspace(0, len(items)-1, n).round().astype(int)]


def finish(pose, goal, shape, amount, *, compact):
    """Compensate short travel by driving farther and keeping a near-axial approach."""
    p = pose[0, :2]
    away = contact.away_from_neighbor(pose, goal)
    delta = goal-p+(.006+.001*amount)*away
    distance = np.linalg.norm(delta)
    if compact:
        turn = np.array([0, 0, 0, -15, 15, -29, 29, -6, 6, 0, 0, 0])
        offset = np.array([0,-24,24,14,-14,-12,12,-6,6,-12,12,0])*.001
        extra = np.array([0,4,4,1,1,2,2,-4,-4,2,2,-8])*.001
    else:
        turn = np.repeat([-57,-36,-22,-12,-6,0,6,12,22,36,57], 6)
        offset = np.tile([-.026,-.012,0.,.012,.026,0.], 11)
        extra = np.tile([.004,.001,0.,.001,.004,-.007], 11)
    angle = np.deg2rad(turn)
    offset *= 1.-.10*amount
    drive = distance*np.cos(angle)+extra+amount*np.clip(.09*distance,.001,.009)
    cmd, ok = contact.rays(shape, p, np.arctan2(delta[1], delta[0])+angle, offset, drive)
    return cmd[ok]


class Strategy:
    def __init__(self, state, origin, goal, layout, remaining, mode, mu):
        self.state, self.origin, self.goal, self.layout = state, origin, goal, layout
        self.remaining, self.mode = remaining, mode
        self.adapt = 0. if mode == 'noadapt' else float(np.clip((mu-.28)/.15, 0., 1.))
        self.field = None
        if mode != 'noback' and remaining > 1:
            self.field = backward.Field(state, origin, goal, layout, remaining-1, self.adapt)

    def settings(self):
        return dict(adapt=self.adapt, back_enabled=self.mode != 'noback',
                    branch_enabled=self.mode != 'nobranch')

    def initial(self, geometry, cache, cap):
        s, g = self.state, self.goal
        cmd = finish(s, g, geometry, self.adapt, compact=cap > 1)
        follow = cache['follow']
        if follow is not None and contact.screen(geometry, follow[None])[0]:
            cmd = np.vstack((follow, cmd))
        if cap > 1:
            stage = contact.proposals(s, g, geometry, 2)
            guide = self.field.guides(s, geometry) if self.field else np.empty((0,5))
            # Leave a short target contact available when long strokes are unsafe.
            delta = g-s[0, :2]
            rescue, ok = contact.rays(geometry, s[0, :2],
                np.arctan2(delta[1],delta[0])+np.deg2rad([-35,-15,0,0,15,35]),
                np.array([-.01,.01,-.012,.012,-.01,.01]), np.full(6, min(.029,.5*np.linalg.norm(delta))))
            cmd = np.vstack((cmd, guide, spread(base.bypass(s,g,geometry), 10), spread(stage, 12), rescue[ok]))
        bodies = np.zeros(len(cmd), dtype=int)
        if cap > 1 and not cache['moves'] and self.remaining >= 3:
            move, body = actions.obstacle(s, geometry, g)
            moves = spread(move, 12)
            cmd = np.vstack((cmd, moves))
            bodies = np.r_[bodies, np.full(len(moves), body, int)]
        return cmd, bodies

    def advice(self, cmd, predicted, q, cache):
        model = cache['executed' if self.mode == 'nobranch' else 'branch']
        policy = learn.cost(model, self.state, self.origin, self.goal, cmd, predicted,
                            self.layout, self.remaining)
        cost = policy if self.field is None else policy+self.field(predicted)
        return cost, q, policy

    def assess(self, paths, peaks, origin, goal, advantage, recovery):
        score, bound, hit = base.assess(paths, peaks, origin, goal, advantage, recovery)
        axis = goal-origin[0, :2]
        axis /= max(1.e-9, np.linalg.norm(axis))
        first = paths[:, 0, 0, 0, :2]
        miss = np.linalg.norm(first-goal, axis=1)
        short = np.maximum((goal-first)@axis-.009, 0.)
        # Reward progress that survives replanning, especially on high friction.
        # Do not allow a final imagined success to mask a stalled first push.
        delay = np.maximum(short-.040*(self.remaining-1), 0.)
        score += (.065+.085*self.adapt)*short+(.18+.25*self.adapt)*delay
        score += .06*np.maximum(miss-.015, 0.)
        score -= .006*np.clip((.010-miss)/.003, 0., 1.)
        return score, bound, hit

    @staticmethod
    def reviews(cap, depth):
        return 4 if cap == 1 else (3, 2, 1, 1)[depth-1]

    @staticmethod
    def log(finalist, cost, policy):
        finalist.update(backward_mm=float(1000*max(0.,cost-policy)), detour_bonus_mm=0.)

    def children(self, layer, paths, safe, rank, depth):
        end = paths[:, 0, -1]
        dist = np.linalg.norm(end[:, 0, :2]-self.goal, axis=1)
        ids = np.flatnonzero(safe & (dist > .006))
        if not len(ids):
            return None
        shift = .008*contact.away_from_neighbor(self.state, self.goal)
        gap = reach._goal_depth(end, self.goal+shift, self.layout)
        best = rank+.55*gap
        keep = []
        if depth == 2:
            # Preserve an open-side path even when it has less immediate progress.
            bend = reach._routes(end, self.state, self.goal)
            drift = np.linalg.norm(end[:,1:,:2]-self.origin[1:,:2],axis=-1).max(1)
            room = gap+.75*np.maximum(drift-.011,0.)+.15*abs(bend-.022)+.18*rank
            for ok in ((bend > .010) & (layer.bodies == 0), layer.bodies > 0):
                options = ids[ok[ids]]
                if len(options):
                    keep.append(int(options[room[options].argmin()]))
        count = {2:5,3:3,4:2}[depth]
        keep.extend(ids[reach._diverse(layer.commands[ids], best[ids], count, .12)])
        more, parents = [], []
        for j in list(dict.fromkeys(keep))[:count]:
            geometry = contact.frame(end[j], self.layout)
            u = finish(end[j], self.goal, geometry, self.adapt, compact=True)
            u = spread(u, 5 if depth == 2 else 4)
            if depth == 2 and dist[j] > .050:
                u = np.vstack((u, spread(base.bypass(end[j],self.goal,geometry), 2)))
            more.extend(u)
            parents.extend([j]*len(u))
        return (np.asarray(more), parents) if parents else None


def plan(observed, goal, remaining, models, inferred, mode, history):
    if mode == 'v46':
        return base.plan(observed, goal, remaining, models, inferred, 'full', history)
    if mode not in ('full','nobranch','noback','noadapt'):
        raise ValueError('Unknown V48 controller')
    result = base.decide(observed, goal, remaining, models, inferred, mode, history, factory=Strategy)
    vision = servo.select(mode, len(history), result)
    result['requested_hz'] = 0. if vision is None else 7.5 if vision is servo.Sparse else 15.
    return result
