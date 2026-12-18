"""V22 uses a shared action grid and belief filter to isolate the spatial impulse readout."""
from functools import partial
import numpy as np
from object_lab.model import CENTER, WIDTH
from constrained_lab import planner as previous
from .model import push,load
from .robot import V20_WEIGHTS,MODES


def load_models(path):
    return load(path),previous.load_models(V20_WEIGHTS)


def turn_cost(reference,now,branches):
    """Penalize target reorientation and extra per-stroke spin, in equivalent metres."""
    q = branches[:,:,0,3:7]
    def angle(b):
        return 2*np.arccos(np.abs((q*b).sum(-1)).clip(0.,1.))
    # Lighter penalty after excessive XY misses on the three development layouts.
    return .002*angle(reference)+.001*angle(now[:,None,0,3:7])


def plan(observed,goal,remaining,models,inferred,mode,history):
    if (mode not in MODES or not np.isfinite(observed).all()
            or remaining not in (1,2,3) or len(history)!=3-remaining):
        raise ValueError('Invalid observation or budget')
    if mode=='v20':
        return previous.plan(observed,goal,remaining,models[1],inferred,'guard',history)
    w = models[0]
    z,post = previous.update(history,inferred,w)
    keep = None
    if len(history)==2:
        prior = plan(history[-1][0],goal,2,models,inferred,mode,history[:-1])
        if len(prior['commands'])==2:
            keep = np.array(prior['commands'][1])
    reference = history[0][0] if history else observed
    cost = partial(turn_cost,reference[0,3:7]) if mode=='orient' else None
    result = previous.actions(observed,goal,remaining,w,inferred,z,post,'guard',not history,keep,
                              predictor=partial(push,impulse=mode!='neural'),branch_cost=cost)
    mass,mu = CENTER+z[0,0,:2]*WIDTH
    result.update(estimated_mass=float(mass),estimated_friction=float(mu),hypotheses=post.tolist())
    return result
