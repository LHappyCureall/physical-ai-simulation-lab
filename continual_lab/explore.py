"""V50. Guarded active contacts and robust camera updates on fresh Franka layouts."""
from functools import partial
import sys

import numpy as np

from discovery_lab import model,planner,robot as old
from passage_lab import servo
from reach_lab import planner as reach
from spatial_lab.robot import SPLITS,robot


PHASES = {'explore':(50061,8), 'test':(50071,4)}
SPLIT,MODEL,BUDGET = old.SPLIT,old.MODEL,old.BUDGET


def protocol(phase):
    seed,n = PHASES[phase]
    groups = {s:(seed+i,n,*SPLITS[s][2:]) for i,s in enumerate(SPLIT,1)}
    return (phase,),groups,partial(robot,splits=groups)


def layouts(phase,split):
    return protocol(phase)[2](split)


def schedule(split):
    return dict(old.schedule(split),protocol='V50',test_role='validation',
                seeds={p:protocol(p)[1][split][0] for p in PHASES},
                recordings=[f'{p}-{i:03d}' for p,(_,n) in PHASES.items() for i in range(n)])


def independence():
    from return_lab import robot as v48
    from passage_lab.score import independence as check
    return check(('v48',v48,v48.BLOCKS),('v49',old,old.PHASES),
                 ('v50',sys.modules[__name__],PHASES))


class Robust(model.Residual):
    """Huber weighting prevents one large innovation dominating a small session."""
    def update(self,x,y):
        if self.frozen:
            raise RuntimeError('Validation updates disabled')
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Nonfinite update')
        innovation = y-x@self.weights()
        weight = min(1.,1./max(1.e-9,np.linalg.norm(innovation/model.CAP)))
        self.precision += weight*np.outer(x,x)
        self.rhs += weight*np.outer(x,y.clip(-2.*model.CAP,2.*model.CAP))
        self.count += 1
        self.weight = float(weight)


def choose(h,start,goal,learner):
    pool = h['finalists']
    winner = h['selected']
    ref = pool[winner]
    if ref['body']:
        return winner,[]
    finish = h['cap'] == 1
    def miss(r):
        return 1000*np.linalg.norm(np.asarray(r['path'][0][0][:2])-goal)
    def admissible(j):
        r = pool[j]
        if j == winner:
            return True
        if not r['feasible'] or r['body'] or (finish and ref['predicted_hit_mass'] >= .5):
            return False
        return (r['cost_m']-ref['cost_m'] <= (.002 if finish else .007)
                and r['peak_mm'] <= min(18.,ref['peak_mm']+3.)
                and miss(r) <= miss(ref)+(2. if finish else 12.))
    keys = {}
    for j,r in enumerate(pool):
        if admissible(j):
            u = tuple(r['commands'][0])
            if u not in keys or r['cost_m'] < pool[keys[u]]['cost_m']:
                keys[u] = j
    options = []
    for j in keys.values():
        r = pool[j]
        u,p = np.array(r['commands'][0]),np.array(r['path'][0])
        x = model.features(start,u,p)
        gain = learner.novelty(x)
        estimated = 1000*np.linalg.norm(learner.predict(x,u,p)[0,:2]-goal)
        score = (gain+.012*min(r['sigma_mm'],6.)-8.*(r['cost_m']-ref['cost_m'])
                 -.006*(estimated-miss(ref))-.005*max(0.,r['peak_mm']-ref['peak_mm']))
        options.append(dict(index=j,logdet=gain,score=float(score)))
    return max(options,key=lambda r:(r['score'],-r['index']))['index'],options


class Agent(planner.Agent):
    def __init__(self):
        # Reuse the V49 observation pipeline, with its original selector disabled.
        super().__init__(passive=True)
        self.model = Robust()

    def observe(self,pose):
        prev = len(self.feedback)
        super().observe(pose)
        if len(self.feedback) > prev:
            row = self.feedback[-1]
            row['weight'] = self.model.weight if row['observed_residual'] is not None else 0.

    def plan(self,observed,goal,remaining,models,inferred,mode,history):
        plan = super().plan(observed,goal,remaining,models,inferred,mode,history)
        if mode == 'test' or not history or not plan['commands']:
            return plan
        h = plan['horizon']
        best = h['selected']
        pick,options = choose(h,observed,goal,self.model)
        plan['exploration'] = dict(baseline=best,selected=pick,candidates=options)
        if pick != best:
            f = h['finalists'][pick]
            commands = f['commands']
            models[2]['follow'] = np.array(commands[1]) if len(commands)>1 else None
            bend = reach._routes(np.array(f['path'][:1]),observed,goal)[0]
            route = 'detour' if len(commands)>1 and bend > .010 else 'direct'
            h.update(selected=pick,route=route,**{k:f[k] for k in ('body','q','risk','peak_mm')})
            plan.update(commands=commands,predicted=f['path'],cost_m=f['cost_m'],sigma_mm=f['sigma_mm'])
            policy = servo.select('full',len(history),plan)
            plan['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
            # Carry the executed candidate's ORIGINAL V46 forecast into the label.
            u,p = np.asarray(commands[0]),np.asarray(f['path'][0])
            x = model.features(observed,u,p)
            self.pending = len(history),u,p,x
            plan['visual_model']['pose'] = self.model.predict(x,u,p).tolist()
        return plan
