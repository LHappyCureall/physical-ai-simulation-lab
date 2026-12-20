"""V44 uses geometry-conditioned recoverability to rank contact prefixes."""
import numpy as np

from coupled_lab.planner import PROB
from reach_lab.planner import _diverse
from refine_lab import planner as base
from . import servo, viability
from .robot import HARD, MODEL

warmup = base.warmup


def load_models(path=MODEL):
    models = base.load_models(HARD)
    models[2]['viability'] = viability.load(path)
    return models


class Recovery:
    # Retain a second-contact search closer to the goal than in V42.
    threshold = .023

    def __init__(self, model):
        self.model = model

    def rank(self, paths, rank, peak, origin, goal, layout, remaining):
        n, m, h = paths.shape[:3]
        prob = PROB if m > 1 else np.ones(1)
        # Use measured initial-to-goal direction to penalize unresolved
        # undershoot, with no reward for crossing the goal line too far.
        u = goal-origin[0, :2]
        u /= max(np.linalg.norm(u), 1.e-9)
        short = np.maximum((goal-paths[:, :, -1, 0, :2])@u-.008, 0.)
        score = rank+.28*(short@prob)
        if self.model is not None and remaining > 1:
            # A forecast after the first contact is what the next RGB-D
            # observation will replace. Never use a future observed pose.
            first = paths[:, :, 0].reshape(-1, 3, 7)
            recovery = viability.predict(self.model, first, origin, goal, layout, remaining-1)
            score -= .034*(np.minimum(recovery.reshape(n, m), .86)@prob)
        if h == 1 and remaining >= 2:
            miss = np.linalg.norm(paths[:, 0, 0, 0, :2]-goal, axis=-1)
            score += np.where(miss > .010, .8*np.maximum(peak-.014, 0.), 0.)
        return score

    def parents(self, original, queues, rank, peak, bodies):
        # Retain an obstacle-first option and a bypass alongside the two
        # best recoverable approaches. Cap all expansion at six parents.
        ok = np.flatnonzero((peak <= .020) & (bodies == 0))
        keep = ok[_diverse(queues[ok], rank[ok], 2, .17)].tolist()
        return list(dict.fromkeys(keep+original))[:6]


def plan(observed, goal, remaining, models, inferred, mode, history):
    if mode not in ('v42', 'fixed', 'novalue', 'full'):
        raise ValueError('Unknown V44 controller')
    model = models[2]['viability']
    policy = None if mode == 'v42' else Recovery(None if mode == 'novalue' else model)
    choice = base.plan(observed, goal, remaining, models, inferred, 'full', history, policy=policy)
    if history and choice['commands'] and policy is not None:
        pose = np.array(choice['predicted'][:1])
        choice['recovery'] = (None if policy.model is None else float(
            viability.predict(model, pose, history[0][0], goal, inferred, remaining-1)[0]))
    selected = servo.select(mode, len(history), choice)
    choice['requested_hz'] = 0. if selected is None else 7.5 if selected is servo.Sparse else 15.
    return choice
