"""V92. Keep the V46 search, change close decisions and recover rejected searches."""
import numpy as np

from bound_lab.planner import world_fee
from continual_lab import response
from continual_lab.planner import trajectory
from passage_lab import planner as base, servo
from recovery_lab.retry import grid
from . import risk, learn, robot, world

warmup = base.warmup
STOPS = ('no admissible contact','no verified trajectory within drift limit')


def load_models(path=robot.MODEL):
    models = base.load_models(robot.POLICY)
    models[2].update(spin=world.load(robot.WORLD),impact=risk.load(),endgame=learn.load(path),
                     guide=response.load(robot.TERMINAL)['full'])
    return models


class Rescue:
    """Run a small one-step target search only if the normal solver returned no lane."""
    def __init__(self,state,origin,goal,layout,remaining,mode,mu):
        self.state,self.origin,self.goal,self.layout = state,origin,goal,layout

    def initial(self,geometry,cache,cap):
        u = grid(self.state,self.goal,self.layout)
        return u,np.zeros(len(u),int)

    def advice(self,u,end,q,cache):
        return np.zeros(len(u)),q,np.zeros(len(u))

    def assess(self,paths,peaks,origin,goal,adjust,recovery):
        return base.assess(paths,peaks,origin,goal,adjust,recovery)

    def children(self,*args):
        return None

    def reviews(self,cap,depth):
        return 4

    def log(self,*args):
        pass

    def settings(self):
        return {}


def rotation(cache,pool,observed,goal,mu,mass,impulse,layout):
    """Evaluate signed orientation changes against the same guide used at training."""
    cmds = [f['commands'] for f in pool]
    guides = [f['path'] for f in pool]
    idx = [j for j,f in enumerate(pool) if f['body']==0]
    if idx:
        x,basis = response.features(observed,np.array([cmds[j][0] for j in idx]),
                     np.array([guides[j][0] for j in idx]),mu,mass,impulse)
        _,change = response.predict(cache['guide'],x,basis,'full')
        for j,d in zip(idx,change):
            guides[j] = trajectory(guides[j],d)
    corrected = world.batch(cache['spin'],observed,cmds,guides,mu,mass,impulse,layout)
    return np.array([np.clip(.24*world_fee(dict(path=p,unrotated=g),goal),-.0015,.0015)
                     for g,(p,_) in zip(guides,corrected,strict=True)])


def revise(result,observed,origin,goal,remaining,mode,cache,impulse,layout,rescued):
    h = result['horizon']
    pool,old = h['finalists'],h['selected']
    mu,mass = result['estimated_friction'],result['estimated_mass']
    probs = risk.predict(cache['impact'],pool,observed,origin,goal,mu,mass)
    value = learn.predict(cache['endgame'],pool,observed,origin,goal,remaining,mu,mass)
    spin = np.zeros(len(pool))
    if mode!='noworld' and sum(f['feasible'] for f in pool)>1:
        spin = rotation(cache,pool,observed,goal,mu,mass,impulse,layout)
    rows = []
    for j,(f,(contact,p,peak)) in enumerate(zip(pool,probs,strict=True)):
        # The conditional classifier was trained on push two only. Other
        # strokes use the physical drift veto and carry no classifier cost.
        warn = min(.005,.012*p+.00018*max(0.,peak-11.)) if remaining==4 and mode!='norisk' else 0.
        fees = dict(risk_m=float(warn),world_m=float(spin[j]),
                    handoff_m=0. if mode=='nohandoff' else float(value[j,0]),
                    learn_m=0. if mode=='nolearn' else float(value[j,1]))
        total = f['cost_m']+sum(fees.values())
        rows.append(dict(contact=float(contact),breach=float(p),drift_mm=float(peak),
                         total_m=total,**fees))
        f.update(base_cost_m=f['cost_m'],cost_m=total)
    pick = min((j for j,f in enumerate(pool) if f['feasible']),key=lambda j:pool[j]['cost_m'])
    chosen = pool[pick]
    if bool(chosen['body'])!=bool(pool[old]['body']):
        if chosen['body']:
            if cache['target_steps'].pop()!=5-remaining:
                raise RuntimeError('Unexpected target history')
            cache['moves'] += 1
        else:
            cache['moves'] -= 1
            cache['target_steps'].append(5-remaining)
    u = chosen['commands']
    cache['follow'] = np.array(u[1]) if len(u)>1 else None
    bend = base.reach._routes(np.array(chosen['path'][:1]),observed,goal)[0]
    route = 'move' if chosen['body'] else ('detour' if len(u)>1 and bend>.010 else 'direct')
    h.update(selected=pick,route=route,relay=dict(prior=old,mode=mode,rescued=rescued,rows=rows),
             **{k:chosen[k] for k in ('body','q','risk','peak_mm')})
    result.update(commands=u,predicted=chosen['path'],cost_m=chosen['cost_m'],sigma_mm=chosen['sigma_mm'])


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in robot.BLOCKS['ablate'][2]:
        raise ValueError('Unknown relay controller')
    args = (observed,goal,remaining,models,inferred,'full',history)
    result = base.decide(*args)
    if history and mode!='norescue' and result.get('reason') in STOPS:
        reason = result['reason']
        initial_count = result.get('evaluated',0)
        result = base.decide(*args,factory=Rescue)
        result.update(fallback=reason,initial_evaluated=initial_count)
    if history and result['commands']:
        revise(result,observed,history[0][0],goal,remaining,mode,models[2],history[-1][3],
               inferred,'fallback' in result)
    policy = servo.select('full',len(history),result)
    result['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return result
