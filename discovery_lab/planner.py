"""V49 intervention on safe V46 finalists with a visual observation after every push."""
from time import perf_counter

import numpy as np

from passage_lab import planner as baseline, servo
from reach_lab import planner as reach
from . import model
from .robot import BUDGET


MARGIN_M = .012


def choose(horizon, start, goal, learner):
    """Maximize information within a band around the baseline's best feasible queue."""
    pool = horizon['finalists']
    best = horizon['selected']
    if pool[best]['body'] != 0:
        return best,[]
    candidates = {}
    for j,row in enumerate(pool):
        extra = row['cost_m']-pool[best]['cost_m']
        if not row['feasible'] or row['body'] != 0 or extra > MARGIN_M:
            continue
        key = tuple(row['commands'][0])
        if key not in candidates or row['cost_m'] < pool[candidates[key]]['cost_m']:
            candidates[key] = j
    options = []
    for j in candidates.values():
        row = pool[j]
        u,end = np.array(row['commands'][0]),np.array(row['path'][0])
        x = model.features(start,u,end)
        gain = learner.novelty(x)
        revised = learner.predict(x,u,end)
        correction = np.linalg.norm(revised[0,:2]-goal)-np.linalg.norm(end[0,:2]-goal)
        penalty = row['cost_m']-pool[best]['cost_m']+correction
        score = gain+.025*min(row['sigma_mm'],10.)-3.*penalty
        options.append(dict(index=j,logdet=gain,score=float(score)))
    winner = max(options,key=lambda r:(r['score'],-r['index']))['index']
    return winner,options


def explore(plan,start,goal,cache,learner):
    h = plan['horizon']
    baseline_index = h['selected']
    pick,options = choose(h,start,goal,learner)
    if pick != baseline_index:
        # The changed command always targets body zero. V46 has already appended
        # this index to target_steps, so only the warm start needs replacement.
        f = h['finalists'][pick]
        u = f['commands']
        cache['follow'] = np.asarray(u[1]) if len(u) > 1 else None
        bend = reach._routes(np.array(f['path'][:1]),start,goal)[0]
        route = 'detour' if len(u)>1 and bend > .010 else 'direct'
        h.update(selected=pick,route=route,**{k:f[k] for k in ('body','q','risk','peak_mm')})
        plan.update(commands=u,predicted=f['path'],cost_m=f['cost_m'],sigma_mm=f['sigma_mm'])
    return dict(baseline=baseline_index,selected=pick,candidates=options)


class Agent:
    """One isolated surface session, then a permanently frozen forecast comparison."""
    def __init__(self, *, passive=False):
        self.passive = passive
        self.model = model.Residual()
        self.pending = None
        self.feedback = []
        self.episode = None

    def begin(self,phase,case):
        if (phase not in ('explore','test') or (phase == 'test') != self.model.frozen
                or self.episode is not None or self.pending is not None):
            raise RuntimeError('Incorrect exploration or evaluation boundary')
        self.episode = phase,case

    def observe(self,pose):
        if self.pending is None:
            return
        k,u,p,x = self.pending
        self.pending = None
        y = None
        if np.isfinite(pose[0]).all():
            y = model.label(u,p,pose)
            self.model.update(x,y)
        self.feedback.append(dict(case=self.episode[1],stroke=k,x=x.tolist(),
                                  observed_residual=None if y is None else y.tolist(),
                                  updates=self.model.count))

    def finish(self,last_pose):
        self.observe(last_pose)
        self.episode = None

    def plan(self,observed,goal,remaining,models,inferred,mode,history):
        if (self.episode is None or mode != self.episode[0] or len(history)+remaining != BUDGET
                or self.model.frozen != (mode == 'test')):
            raise ValueError('Decision outside the assigned session')
        self.observe(observed)
        plan = baseline.plan(observed,goal,remaining,models,inferred,'full',history)
        if not history or not plan['commands']:
            return plan
        if mode == 'explore' and not self.passive:
            plan['exploration'] = explore(plan,observed,goal,models[2],self.model)
            policy = servo.select('full',len(history),plan)
            plan['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
        u = np.asarray(plan['commands'][0])
        p = np.asarray(plan['predicted'][0])
        eligible = plan['horizon']['body'] == 0
        adjusted = p
        if eligible:
            x = model.features(observed,u,p)
            adjusted = self.model.predict(x,u,p)
            if mode == 'explore':
                self.pending = len(history),u,p,x
        # Neither probe nor obstacle movements train the target response head.
        # The V46 servo reference remains the baseline prediction in both phases.
        plan['visual_model'] = dict(eligible=eligible,updates=self.model.count,pose=adjusted.tolist())
        return plan

    def timed(self,*inputs):
        start = perf_counter()
        result = self.plan(*inputs)
        result['planning_ms'] = 1000.*(perf_counter()-start)
        return result
