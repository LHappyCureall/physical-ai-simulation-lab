"""V148. Evaluate multi-step credit on the verified shortlist before descent."""
import numpy as np
import torch

from brake_lab import planner as parent
from brake_lab.planner import encoder, WORKERS, preflight
from descent_lab.planner import sweep, lateral as rotation, commit
from focus_lab import learn
from phase_lab import contact
from . import budget, credit, early, lateral

MODES = ('v144','full','norl','nobudget','nolateral','noearly','nospin','v46')


def load_models(path=parent.robot.MODEL):
    from . import spin
    models = parent.load_models(path)
    cache = models[2]
    cache.update(credit148=credit.load(),spin148=spin.load(),
                 narrow148=budget.Narrow(cache['sweep'].device))
    early.load()
    lateral.load()
    return models


def warmup(models,layout,gpu=False):
    setup = parent.warmup(models,layout,gpu=gpu)
    if 'narrow148' in models[2]:
        models[2]['narrow148'].warmup()
    return setup


def select_servo(mode,k,p):
    base = parent.select_servo('v46' if mode=='v46' else 'full',k,p)
    if not k or mode in ('v144','v46') or base is None:
        return base
    return early.Controller(base,p,lateral_enabled=mode!='nolateral',early_enabled=mode!='noearly')


@torch.inference_mode()
def plan(observed,goal,remaining,models,inferred,mode,history,*,last_event=None):
    if mode=='twin':
        mode = 'full'
    if mode not in MODES:
        raise ValueError('Unknown V148 mode')
    if mode in ('v144','v46'):
        return parent.plan(observed,goal,remaining,models,inferred,
                           'full' if mode=='v144' else mode,history,last_event=last_event)
    p = budget.plan(observed,goal,remaining,models,inferred,mode,history)
    if not history:
        return p
    trigger = bool(last_event and last_event['latched'])
    p['recovery'] = dict(trigger=trigger,active=trigger,changed=False)
    if not p['commands']:
        return p
    from . import spin
    h,cache = p['horizon'],models[2]
    pool = h['finalists']
    ids = [i for i,f in enumerate(pool) if f['feasible']]
    candidates = [pool[i] for i in ids]
    mu = p['estimated_friction']
    learn.price(candidates,cache['learn130'],observed,history[0][0],goal,remaining,mu,'full')
    xy = np.array([f['commands'][0][:2] for f in candidates])
    gaps = sweep.assess(xy,cache['response128'],observed,inferred)
    args = (observed,history[0][0],goal,remaining,mu,p['estimated_mass'],history,candidates)
    trajectories = contact.predict(cache['contact137'],*args)
    returns = credit.predict(cache['credit148'],cache['utility143'],*args)
    forecasts = []

    def predict(_net,state,commands,guides,*args):
        return spin.forecast(cache['spin148'],state,[c[:1] for c in commands],
                             [g[:1] for g in guides],*args,history=history,
                             details=forecasts,nospin=mode=='nospin')

    rotation.rotation(cache,candidates,observed,goal,mu,p['estimated_mass'],history[-1][3],
                      inferred,forecast=predict,allow_single=True)
    rows = [None]*len(pool)
    for i,g,f,t,r in zip(ids,gaps,forecasts,trajectories,returns,strict=True):
        row = rows[i] = parent.charge(g,f,t,r,mode,trigger)
        pool[i]['cost_m'] += row['fee_m']
        row['total_m'] = float(pool[i]['cost_m'])
    valid = [i for i in ids if not rows[i]['blocked']]
    pick = min(valid,key=lambda i:rows[i]['total_m'],default=None)
    counter = min(valid,key=lambda i:rows[i]['total_m']-rows[i]['recover_m'],default=None)
    p['recovery']['changed'] = counter!=pick
    p['descent128'] = dict(prior=int(h['selected']),proposed=pick,selected=pick,checks=[],rows=rows)
    commit(p,pick,observed,goal,remaining,cache,'full')
    return p
