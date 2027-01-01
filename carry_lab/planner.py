"""V168. Evaluate multi-step credit on the verified shortlist before descent."""
import numpy as np
import torch

from brake_lab import planner as parent
from brake_lab.planner import encoder, WORKERS
from descent_lab.planner import sweep, lateral as rotation, commit
from focus_lab import learn
from phase_lab import contact
from repeat_lab import planner as v148, budget
from steady_lab import planner as v156
from evidence_lab import planner as v164
from belief_lab import joint
from . import returns as branch, axes as correction, rebuild

MODES = ('v148','v164','full','norl','norepeat','noaxes','novision','nospin','v46')
warmup = v148.warmup
preflight = v156.preflight


def load_models(path=parent.robot.MODEL):
    from . import spin
    models = v164.load_models(path)
    models[2].update(stable168=branch.load(),spin167=spin.load())
    correction.load()
    rebuild.load()
    return models


def expert(mode, exposure, reverse, tail, sensor, peak, braked, contact=0.):
    """Route only the optional two-axis correction. The base brake always has priority."""
    if (braked or sensor['vision_missing'] or peak>=10. or exposure>=.8
            or sensor['vision_sigma_mm']>.65 or tail>=.35 or contact>=.5):
        return 'guard'
    if contact>=.20 or reverse>.40 or tail>=.15 or exposure>=.35 or sensor['vision_sigma_mm']>.25:
        return 'damped'
    return 'joint'


def extra_ticks(times,seconds):
    """Halve the sample period across contact and the start of lift, keeping all nominal samples."""
    if not np.isfinite(seconds) or seconds<=0.:
        raise ValueError('Invalid stroke time')
    return {(a+b)//2 for a,b in zip(times,times[1:]) if .30*240*seconds<=a<240*(seconds+.08)
            and b-a>=8}


class Servo(v156.Servo):
    def __init__(self,base,mode,p):
        super().__init__(base,'full',p)
        self.mode = mode
        d = p['descent128']
        r = d['rows'][d['selected']]
        self.hazard = r['exposure'],r['reverse_prob'],r['prob']
        # Never use simulated friction. The contact head consumes the probe estimate.
        self.contact = float(r['rl']['branch']['contact_risk'])
        self.memory = r['memory_risk'],r['memory_support']
        self.tracker = rebuild.Tracker()
        self.previous_target = None
        self.shadow_stop = False
        self.shadow_peak = 0.
        self.refresh = r['refresh_requested']
        self.extra = set()

    def schedule(self,cmd):
        nominal = list(super().schedule(cmd))
        self.extra = extra_ticks(nominal,cmd[4]) if self.refresh else set()
        return sorted(set(nominal)|self.extra)

    def feedback(self,pose,start,reset,goal,cmd,predicted,tick,previous):
        estimate = self.filter.update(pose,start,cmd,tick)
        sensor = self.filter.report
        reconstructed = self.tracker.update(estimate,start,cmd,predicted,tick)
        active = self.mode!='novision'
        shadow = self.tracker.guard(reset,active,*self.memory)
        self.shadow_stop |= shadow['shadow_brake']
        self.shadow_peak = max(self.shadow_peak,shadow['shadow_drift_mm'])
        gate = expert(self.mode,*self.hazard,sensor,max(self.servo.peak,self.shadow_peak),
                      self.servo.braked or self.shadow_stop,self.contact)
        # Only use a recent hidden pose as a velocity reference when vision returns.
        # Neither the base servo nor the inherited guards receive synthetic measurements.
        sample = None
        if self.servo.target:
            sample = joint.measure(estimate,start,goal,cmd,predicted,tick,previous,self.servo.mu,
                                   self.servo.mass,self.previous_target)
            if not self.tracker.stale[0] or (active and self.tracker.age[0]<=16):
                self.previous_target = tick,reconstructed[0,:2].copy()
        self.servo.enabled = gate!='guard'
        delta = self.servo.feedback(estimate,start,reset,goal,cmd,predicted,tick,previous)
        row = self.servo.events[-1].copy()
        scale = 1.
        if row['joint_active']:
            scale = float(np.clip(.70-min(.4,sensor['vision_sigma_mm']*.35),.30,.70))
            if gate=='damped':
                scale *= .4
            axes = np.stack(joint.lateral.prior.basis(cmd))
            u = np.array([row['joint_forward_mm'],row['joint_left_mm']])
            delta = delta-.001*(1.-scale)*(u@axes)
            row.update(joint_forward_mm=float(scale*u[0]),joint_left_mm=float(scale*u[1]))
        delta = correction.adjust(correction.load(),sample,cmd,tick,previous,delta,gate,self.servo.peak,
                                  self.servo.braked,row,self.mode!='noaxes' and not sensor['vision_missing'])
        # A high predicted displacement during an outage can suppress positive travel only.
        if self.shadow_stop:
            u = joint.lateral.prior.basis(cmd)[0]
            delta = delta-max(0.,float(delta@u))*u
        self.events.append(dict(**row,**sensor,**shadow,shadow_stop=self.shadow_stop,
                                joint_scale=scale,expert=gate,refresh_requested=self.refresh,
                                extra_frame=tick in self.extra))
        return delta


def select_servo(mode,k,p):
    if mode=='v164':
        return v164.select_servo('full',k,p)
    base = v148.select_servo('v46' if mode=='v46' else 'full',k,p)
    if not k or mode in ('v148','v46') or base is None:
        return base
    return Servo(base,mode,p)


def require_progress(rows):
    """A risk discount cannot by itself convert negative predicted task return into a bonus."""
    from brake_lab.utility import charge
    for row in rows:
        if not row:
            continue
        value = row['rl']
        b = value['branch']
        if b['change']<=0. or b['return_mean']>0.:
            continue
        original = charge(value,True)
        diff = original-row['rl_m']
        row['total_m'] += diff
        row['fee_m'] += diff
        row['rl_m'] = original
        value['gain'] = value['prior']['gain']
        b.update(reason='raw return veto',excess=0.,change=0.,restricted=True)


@torch.inference_mode()
def plan(observed,goal,remaining,models,inferred,mode,history,*,last_event=None):
    if mode=='twin':
        mode = 'full'
    if mode not in MODES:
        raise ValueError('Unknown V168 mode')
    if mode=='v164':
        return v164.plan(observed,goal,remaining,models,inferred,'full',history,last_event=last_event)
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
    returns = branch.predict(cache,mode,*args)
    forecasts = []

    def predict(_net,state,commands,guides,*args):
        return spin.forecast(cache['spin167'],state,[c[:1] for c in commands],
                             [g[:1] for g in guides],*args,history=history,
                             details=forecasts,nospin=mode=='nospin')

    rotation.rotation(cache,candidates,observed,goal,mu,p['estimated_mass'],history[-1][3],
                      inferred,forecast=predict,allow_single=True)
    drift = float(1000*np.linalg.norm(observed[1:,:2]-history[0][0][1:,:2],axis=1).max())
    rows = [None]*len(pool)
    for i,g,f,t,r in zip(ids,gaps,forecasts,trajectories,returns,strict=True):
        row = rows[i] = parent.charge(g,f,t,r,mode,trigger)
        row.update(refresh_score=float(f.get('refresh_score',0.)),
                   refresh_requested=bool(f.get('refresh_requested',False)))
        row.update({key:float(f.get(key,0.)) for key in ('memory_risk','memory_support','memory_shift_deg')})
        v156.surcharge(row,drift,last_event,remaining,'full')
        pool[i]['cost_m'] += row['fee_m']
        row['total_m'] = float(pool[i]['cost_m'])
    branch.compete(rows,mode)
    require_progress(rows)
    for i in ids:
        pool[i]['cost_m'] = rows[i]['total_m']
    valid = [i for i in ids if not rows[i]['blocked']]
    pick = min(valid,key=lambda i:rows[i]['total_m'],default=None)
    counter = min(valid,key=lambda i:rows[i]['total_m']-rows[i]['recover_m'],default=None)
    p['recovery']['changed'] = counter!=pick
    p['descent128'] = dict(prior=int(h['selected']),proposed=pick,selected=pick,checks=[],rows=rows)
    commit(p,pick,observed,goal,remaining,cache,'full')
    return p
