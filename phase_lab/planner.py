"""V140. Reprice traces through the end of lift before commanding the robot."""
import numpy as np
import torch

from focus_lab import learn
from pivot_lab import planner as parent
from descent_lab.planner import encoder, warmup, WORKERS, sweep, lateral, commit, price
from . import robot, fast, spin, contact, safe


def load_models(path=robot.MODEL):
    models = parent.load_models(path)
    models[2].update(contact137=contact.load(),safe138=safe.load(),spin139=spin.load())
    return models


def select_servo(mode,k,p):
    return parent.select_servo('v46' if mode=='v46' else 'full',k,p)


def preflight(p,pose,tick,observed,goal,remaining,models,inferred,mode,history,*,tcp):
    return parent.preflight(p,pose,tick,observed,goal,remaining,models,inferred,
                            'v46' if mode=='v46' else 'full',history,tcp=tcp)


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode in ('v136','v46'):
        return parent.plan(observed,goal,remaining,models,inferred,
                           'full' if mode=='v136' else mode,history)
    if mode not in robot.CONTROLS:
        raise ValueError('Unknown V140 mode')
    return reviewed(observed,goal,remaining,models,inferred,mode,history)


def charge(gap,angular,phase,rl,mode):
    row = price(gap,angular,'full')
    probability = phase['breach']
    peak = phase['peak_mm']
    if not 0.<=probability<=1. or not 0.<=peak<float('inf'):
        raise ValueError('Nonfinite stroke risk')
    risk = 0. if mode=='norisk' else min(.020,.018*probability+.0005*max(0.,peak-15.))
    veto = mode!='norisk' and probability>=.70
    update = safe.charge(rl,mode=='norl')
    row.update(phase=phase,rl=rl,risk_block=veto,risk_m=risk,rl_m=update,
               blocked=row['blocked'] or veto,fee_m=row['fee_m']+risk+update)
    return row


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
    # Use the unmodified nominal trajectory at the decision boundary, before
    # overwriting yaw in the angular review.
    args = (observed,history[0][0],goal,remaining,mu,p['estimated_mass'],history,candidates)
    trajectories = contact.predict(cache['contact137'],*args)
    returns = safe.predict(cache['safe138'],*args)
    forecasts = []

    def predict(_net,state,commands,guides,*args):
        # The controller consumes only the first prediction at the descent.
        return spin.forecast(cache['spin139'],state,[c[:1] for c in commands],
                             [g[:1] for g in guides],*args,history=history,
                             details=forecasts,nospin=mode=='nospin')

    # Use exactly the same target-response guidance as the matched open-loop audit.
    lateral.rotation(cache,candidates,observed,goal,mu,p['estimated_mass'],history[-1][3],
                     inferred,forecast=predict,allow_single=True)
    rows = [None]*len(pool)
    for i,g,f,t,r in zip(ids,gaps,forecasts,trajectories,returns,strict=True):
        row = rows[i] = charge(g,f,t,r,mode)
        pool[i]['cost_m'] += row['fee_m']
        row['total_m'] = float(pool[i]['cost_m'])
    valid = [i for i in ids if not rows[i]['blocked']]
    pick = min(valid,key=lambda i:rows[i]['total_m'],default=None)
    p['descent128'] = dict(prior=int(h['selected']),proposed=pick,selected=pick,checks=[],rows=rows)
    commit(p,pick,observed,goal,remaining,cache,'full')
    return p
