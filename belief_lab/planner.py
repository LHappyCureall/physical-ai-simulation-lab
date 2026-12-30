"""V152. Evaluate multi-step credit on the verified shortlist before descent."""
import numpy as np
import torch

from brake_lab import planner as parent
from brake_lab.planner import encoder, WORKERS
from descent_lab.planner import sweep, lateral as rotation, commit
from focus_lab import learn
from phase_lab import contact
from repeat_lab import planner as v148, budget
from . import returns as branch, joint, vision

MODES = ('v148','full','norl','norisk','nofilter','nojoint','nospin','v46')
warmup = v148.warmup


def load_models(path=parent.robot.MODEL):
    from . import spin
    models = v148.load_models(path)
    models[2].update(branch152=branch.load(),spin150=spin.load())
    vision.load()
    joint.load()
    return models


class Servo:
    """Reset the estimator on each approach, preserve missing body masks."""
    include_lift = True

    def __init__(self,base,mode,p):
        self.hz = base.hz
        self.servo = joint.Controller(base,p,enabled=mode!='nojoint')
        self.filter = vision.Filter()
        self.apply = mode!='nofilter'
        self.events = []

    def schedule(self,cmd):
        return self.servo.schedule(cmd)

    def feedback(self,pose,start,reset,goal,cmd,predicted,tick,previous):
        estimate = self.filter.update(pose,start,cmd,tick)
        delta = self.servo.feedback(estimate if self.apply else pose,start,reset,goal,cmd,predicted,tick,previous)
        self.events.append(dict(**self.servo.events[-1],**self.filter.report))
        return delta


def select_servo(mode,k,p):
    base = v148.select_servo('v46' if mode=='v46' else 'full',k,p)
    if not k or mode in ('v148','v46') or base is None:
        return base
    return Servo(base,mode,p)


def preflight(p,pose,tick,observed,goal,remaining,models,inferred,mode,history,*,tcp):
    if mode not in ('v46','v148','nofilter'):
        pose = vision.preflight(pose,observed)
    return v148.preflight(p,pose,tick,observed,goal,remaining,models,inferred,
                          'v46' if mode=='v46' else 'full',history,tcp=tcp)


def surcharge(row,drift,event,remaining,mode):
    """Increase the cost of risky contact as sensed uncertainty and neighbor displacement grow."""
    sigma = event.get('vision_sigma_mm',0.) if event and mode!='nofilter' else 0.
    missing = event.get('vision_missing',0) if event and mode!='nofilter' else 0
    spread = row.get('moment_spread_deg',0.)
    peak = row['phase']['peak_mm']
    if not np.isfinite([sigma,missing,drift,spread,peak]).all() or remaining not in range(1,5):
        raise ValueError('Invalid risk inputs')
    exposure = min(1.,max(0.,drift-5.)/15.+.20*min(1.,sigma)+.20*missing)
    angular = min(1.,row['prob']+.25*min(1.,spread/15.))
    contact = min(1.,row['phase']['breach']+max(0.,peak-10.)/20.)
    mm = (.40+exposure)*(.8*angular+(1.20+.15*remaining)*contact)
    row.update(exposure=float(exposure),adaptive_m=0. if mode=='norisk' else .001*min(4.,float(mm)))
    row['fee_m'] += row['adaptive_m']


@torch.inference_mode()
def plan(observed,goal,remaining,models,inferred,mode,history,*,last_event=None):
    if mode=='twin':
        mode = 'full'
    if mode not in MODES:
        raise ValueError('Unknown V152 mode')
    if mode in ('v148','v46'):
        return v148.plan(observed,goal,remaining,models,inferred,
                           'full' if mode=='v148' else mode,history,last_event=last_event)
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
    returns = branch.predict(cache,*args)
    forecasts = []

    def predict(_net,state,commands,guides,*args):
        return spin.forecast(cache['spin150'],state,[c[:1] for c in commands],
                             [g[:1] for g in guides],*args,history=history,
                             details=forecasts,nospin=mode=='nospin')

    rotation.rotation(cache,candidates,observed,goal,mu,p['estimated_mass'],history[-1][3],
                      inferred,forecast=predict,allow_single=True)
    drift = float(1000*np.linalg.norm(observed[1:,:2]-history[0][0][1:,:2],axis=1).max())
    rows = [None]*len(pool)
    for i,g,f,t,r in zip(ids,gaps,forecasts,trajectories,returns,strict=True):
        row = rows[i] = parent.charge(g,f,t,r,mode,trigger)
        surcharge(row,drift,last_event,remaining,mode)
        pool[i]['cost_m'] += row['fee_m']
        row['total_m'] = float(pool[i]['cost_m'])
    valid = [i for i in ids if not rows[i]['blocked']]
    pick = min(valid,key=lambda i:rows[i]['total_m'],default=None)
    counter = min(valid,key=lambda i:rows[i]['total_m']-rows[i]['recover_m'],default=None)
    p['recovery']['changed'] = counter!=pick
    p['descent128'] = dict(prior=int(h['selected']),proposed=pick,selected=pick,checks=[],rows=rows)
    commit(p,pick,observed,goal,remaining,cache,'full')
    return p
