"""V176. Choose a contact and coordinate event sensing, compensation and braking."""
import numpy as np
import torch

from brake_lab import planner as parent
from brake_lab.planner import encoder, WORKERS
from descent_lab.planner import sweep, lateral as rotation, commit
from focus_lab import learn
from phase_lab import contact
from repeat_lab import planner as v148
from steady_lab import planner as v156
from carry_lab import planner as v168
from carry_lab import axes as correction, rebuild
from belief_lab import joint
from pulse_lab import planner as v172, clock
from . import returns as branch, runout, side, search
from pulse_lab.stop import Stop

MODES = ('v148','v172','full','norl','norepeat','norunout','noside','nospin','v46')
warmup = v148.warmup
preflight = v156.preflight


def load_models(path=parent.robot.MODEL):
    from . import spin
    models = v172.load_models(path)
    models[2].update(stable176=branch.load(),spin175=spin.load(),side174=side.load())
    runout.load()
    return models


expert = v168.expert
extra_ticks = v168.extra_ticks


class Servo(v168.Servo):
    def __init__(self,base,mode,p,k):
        super().__init__(base,mode,p)
        self.second = k==1
        self.plan = p
        self.stop = Stop()
        self.runout = runout.Estimator()

    def schedule(self,cmd):
        ticks = super().schedule(cmd)
        self.original = self.extra.copy()
        if self.second and self.extra:
            base = set(ticks)-self.extra
            self.extra = clock.allocate(base,self.extra,cmd,self.plan)
            return sorted(base|self.extra)
        return ticks

    def feedback(self,pose,start,reset,goal,cmd,predicted,tick,previous):
        estimate = self.filter.update(pose,start,cmd,tick)
        sensor = self.filter.report
        reconstructed = self.tracker.update(estimate,start,cmd,predicted,tick)
        active = True
        shadow = self.tracker.guard(reset,active,*self.memory)
        self.shadow_stop |= shadow['shadow_brake']
        self.shadow_peak = max(self.shadow_peak,shadow['shadow_drift_mm'])
        gate = expert(self.mode,*self.hazard,sensor,max(self.servo.peak,self.shadow_peak),
                      self.servo.braked or self.shadow_stop or self.stop.latched,self.contact)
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
                                  self.servo.braked,row,not sensor['vision_missing'])
        # A high predicted displacement during an outage can suppress positive travel only.
        if self.shadow_stop:
            u = joint.lateral.prior.basis(cmd)[0]
            delta = delta-max(0.,float(delta@u))*u
        delta = self.stop.apply(estimate,reconstructed,start,reset,goal,cmd,predicted,tick,previous,
                                delta,row,shadow,sensor,True)
        self.runout.update(estimate,reconstructed,start,reset,goal,cmd,predicted,tick,previous,
                           delta,row,shadow,sensor)
        self.events.append(dict(**row,retimed=tick in self.extra-self.original,**sensor,**shadow,shadow_stop=self.shadow_stop,
                                joint_scale=scale,expert=gate,refresh_requested=self.refresh,
                                extra_frame=tick in self.extra))
        return delta


def select_servo(mode,k,p):
    if mode=='v172':
        return v172.select_servo('full',k,p)
    base = v148.select_servo('v46' if mode=='v46' else 'full',k,p)
    if not k or mode in ('v148','v46') or base is None:
        return base
    return Servo(base,mode,p,k)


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
        raise ValueError('Unknown V176 mode')
    if mode=='v172':
        return v172.plan(observed,goal,remaining,models,inferred,'full',history,last_event=last_event)
    if mode in ('v148','v46'):
        return v148.plan(observed,goal,remaining,models,inferred,
                           'full' if mode=='v148' else mode,history,last_event=last_event)
    p = search.plan(observed,goal,remaining,models,inferred,mode,history,last_event)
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
        return spin.forecast(cache['spin175'],state,commands,guides,*args,history=history,
                             details=forecasts,nospin=mode=='nospin')

    # Evaluate full verified paths, including their corrected swept edges.
    angular = rotation.rotation(cache,candidates,observed,goal,mu,p['estimated_mass'],history[-1][3],
                      inferred,forecast=predict,allow_single=True)
    drift = float(1000*np.linalg.norm(observed[1:,:2]-history[0][0][1:,:2],axis=1).max())
    rows = [None]*len(pool)
    for j,(i,g,f,t,r) in enumerate(zip(ids,gaps,forecasts,trajectories,returns,strict=True)):
        row = rows[i] = parent.charge(g,f,t,r,mode,trigger)
        row.update(trigger_threshold=float(f.get('trigger_threshold',cache['spin175']['prior']['threshold'])),
                   refresh_score=float(f.get('refresh_score',0.)),
                   refresh_requested=bool(f.get('refresh_requested',False)))
        row.update({key:float(f.get(key,0.)) for key in ('memory_risk','memory_support','memory_shift_deg')})
        v156.surcharge(row,drift,last_event,remaining,'full')
        row.update(world175_m=angular[j][0],forecast_steps=len(candidates[j]['commands']))
        row['fee_m'] += row['world175_m']
        pool[i]['cost_m'] += row['fee_m']
        row['total_m'] = float(pool[i]['cost_m'])
    if p['regain']['active']:
        hints = side.assess(cache['side174'],observed,history[0][0],goal,mu,candidates)
        for i,hint in zip(ids,hints,strict=True):
            if hint:
                rows[i]['side174'] = hint
                rows[i]['total_m'] += hint['fee_m']
                rows[i]['fee_m'] += hint['fee_m']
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
