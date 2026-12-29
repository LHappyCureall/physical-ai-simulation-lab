"""V136. Joint rotation review and lateral policy with verified action proposals."""
import numpy as np
import torch

from focus_lab import planner as parent, learn
from descent_lab.planner import encoder, warmup, WORKERS, sweep, lateral, commit, price
from . import robot, fast, spin, actor, lateral_control


def load_models(path=robot.MODEL):
    models = parent.load_models(path)
    models[2].update(actor134=actor.load(),spin135=spin.load())
    lateral_control.load()
    return models


def select_servo(mode,k,p):
    control = parent.select_servo('v46' if mode=='v46' else 'full',k,p)
    if control is None or mode in ('v132','v46','noservo') or not k:
        return control
    if k<2 or p['horizon']['body']:
        return control
    return lateral_control.Adaptive(control,lateral_control.load())


def preflight(p,pose,tick,observed,goal,remaining,models,inferred,mode,history,*,tcp):
    return parent.preflight(p,pose,tick,observed,goal,remaining,models,inferred,
                            'v46' if mode=='v46' else 'full',history,tcp=tcp)


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode in ('v132','v46'):
        return parent.plan(observed,goal,remaining,models,inferred,
                           'full' if mode=='v132' else mode,history)
    if mode not in robot.CONTROLS:
        raise ValueError('Unknown V136 mode')
    return reviewed(observed,goal,remaining,models,inferred,mode,history)


@torch.inference_mode()
def reviewed(observed,goal,remaining,models,inferred,mode,history):
    p = fast.plan(observed,goal,remaining,models,inferred,mode,history)
    if not history or not p['commands']:
        return p
    h,cache = p['horizon'],models[2]
    pool = h['finalists']
    ids = [i for i,f in enumerate(pool) if f['feasible']]
    candidates = [pool[i] for i in ids]
    mu = p['estimated_friction']
    learn.price(candidates,cache['learn130'],observed,history[0][0],goal,remaining,mu,mode)
    xy = np.array([f['commands'][0][:2] for f in candidates])
    gaps = sweep.assess(xy,cache['response128'],observed,inferred)
    forecasts = []

    def predict(_net,state,commands,guides,*args):
        # The controller consumes only the first prediction at the descent.
        return spin.forecast(cache['spin135'],state,[c[:1] for c in commands],
                             [g[:1] for g in guides],*args,history=history,
                             details=forecasts,nospin=mode=='nospin')

    # Use exactly the same target-response guidance as the matched open-loop audit.
    lateral.rotation(cache,candidates,observed,goal,mu,p['estimated_mass'],history[-1][3],
                     inferred,forecast=predict,allow_single=True)
    rows = [None]*len(pool)
    for i,g,f in zip(ids,gaps,forecasts,strict=True):
        row = rows[i] = price(g,f,'full')
        pool[i]['cost_m'] += row['fee_m']
        row['total_m'] = float(pool[i]['cost_m'])
    valid = [i for i in ids if not rows[i]['blocked']]
    pick = min(valid,key=lambda i:rows[i]['total_m'],default=None)
    p['descent128'] = dict(prior=int(h['selected']),proposed=pick,selected=pick,checks=[],rows=rows)
    commit(p,pick,observed,goal,remaining,cache,'full')
    return p
