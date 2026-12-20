"""V47. Predict joint success and undershoot with a correction to V45 log odds."""
from pathlib import Path

import numpy as np

from passage_lab import policy as v45


DEFAULT = Path(__file__).resolve().parents[1]/'reference/return/learning/weights.npz'
NAMES = v45.NAMES+('prior_joint', 'prior_short', 'stalled_progress', 'slow_approach',
                   'needed_per_push', 'hit_margin', 'short_after_last', 'tight_turn',
                   'contact_short', 'push_efficiency', 'recent_pressure')
WIDTH = len(NAMES)


def load(path=DEFAULT):
    with np.load(path, allow_pickle=False) as z:
        m = dict(z)
    required = dict(mean=(WIDTH,), std=(WIDTH,), w=(WIDTH,2), b=(2,),
                    base_mean=(v45.WIDTH,), base_std=(v45.WIDTH,),
                    base_w=(v45.WIDTH,2), base_b=(2,))
    if (m.keys() != required.keys() or any(m[k].shape != shape or not np.isfinite(m[k]).all()
                                          for k,shape in required.items())
            or (m['std'] <= 0.).any() or (m['base_std'] <= 0.).any()):
        raise ValueError('Invalid V47 model')
    return m


def embed(model, x, history):
    """All inputs are available before making the first contact of the queue."""
    prior = ((x-model['base_mean'])/model['base_std']).clip(-3.5,3.5)@model['base_w']+model['base_b']
    miss, drift, remaining, short, gap, advance, turn, travel = (
        x[:,v45.NAMES.index(k)] for k in
        ('miss','drift','remaining','undershoot','support_after_travel','advance',
         'target_turn','command_travel'))
    done = 5.-remaining
    return np.column_stack((x, prior, np.maximum(.025*done-history,0.),
                            (history+advance)/(done+1.), np.maximum(short,0.)/np.maximum(remaining-1.,1.),
                            np.maximum(.010-miss,0.), (remaining == 1)*np.maximum(short-.010,0.),
                            turn*np.maximum(0.,.010-gap), np.maximum(0.,.010-gap)*np.maximum(short,0.),
                            advance/np.maximum(travel,.010), drift/np.maximum(done,1.)))


def progress(state, origin, goal):
    axis = goal-origin[0,:2]
    return (state[0,:2]-origin[0,:2])@axis/max(np.linalg.norm(axis),1.e-9)


def probabilities(model, x):
    prior = x[:,v45.WIDTH:v45.WIDTH+2]
    z = ((x-model['mean'])/model['std']).clip(-3.5,3.5)@model['w']+model['b']
    return 1./(1.+np.exp(-(prior+z).clip(-35.,35.)))


def cost(model, state, origin, goal, commands, predicted, layout, remaining):
    """Signed additive score in metres. Lower is better, maximum magnitude 12 mm."""
    x = v45.features(state,origin,goal,commands,predicted,layout,remaining)
    f = embed(model,x,progress(state,origin,goal))
    joint,short = probabilities(model,f).T
    return np.clip(.016*(.5-joint)+.008*(short-.5),-.012,.012)*(.25 if remaining == 1 else 1.)
