"""V87. Explore the action immediately preceding a historical stop in Isaac Sim."""
from copy import deepcopy

import numpy as np
from bound_lab import robot
from budget_lab.branch import MODES, advance, history
from budget_lab.train import returns
from cycle_lab.branch import variation as contrast
from object_lab.observations import digest
from passage_lab import servo
from pose_lab.audit import read
from reach_lab import planner as reach

# Freeze the eligible V84 training split before measuring either new branch.
DESIGN = {'low': ((13,4),(14,4)), 'high': ((3,4),(18,4)),
          'west': ((7,4),(11,4),(13,4),(21,3)),
          'east': ((0,4),(2,4),(12,4),(14,4),(16,3))}


def source(split,case):
    return robot.ROOT/'paired'/split/f'full-{case:03d}'


def variation(original,candidate):
    """Prefer a different route with room for a finish at acceptable drift."""
    row = contrast(original,candidate)
    tail = np.sort(np.asarray(candidate['raw_peaks_mm'])[:,0])[-2:].mean()
    miss = min(80.,candidate['residual_mm'])
    penalty = .015*tail+.008*miss+6.*candidate['guard_cost_m']
    score = .40*candidate['value']+.35*candidate['reach']+.25*row['contrast']-penalty
    if not np.isfinite(score):
        raise ValueError('Invalid branch score')
    return dict(row,score=float(score),tail_mm=float(tail),residual_mm=float(miss),penalty=float(penalty))


def choose(plan):
    h = plan['horizon']
    pool = h['finalists']
    options = [j for j,f in enumerate(pool) if f['feasible'] and f['peak_mm']<=20.
               and f['commands'][0]!=plan['commands'][0]]
    scores = {j:variation(pool[h['selected']],pool[j])['score'] for j in options}
    return min(options,key=lambda j:(-scores[j],pool[j]['cost_m'],j),default=None)


def eligible(split):
    """Take all drift-compliant pre-stop decisions with a distinct verified alternative."""
    cases = []
    for i in range(22):
        stem = source(split,i)
        log = read(stem.with_suffix('.json'))
        k = len(log['actions'])-1
        if log['status']!='planner stop' or not 1<=k<=3:
            continue
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
            _,ok,breach = returns(z['state'],z['ticks'],z['goal'])
            plan = log['plans'][k]
            np.testing.assert_array_equal(z['actions'][k],plan['commands'][0])
        if not (ok or breach) and choose(plan) is not None:
            cases.append((i,k+1))
    return tuple(cases)


def schedule(split):
    if eligible(split)!=DESIGN[split]:
        raise ValueError('Incomplete failure selection')
    cases = []
    for order,(i,push) in enumerate(DESIGN[split]):
        stem = source(split,i)
        plan = read(stem.with_suffix('.json'))['plans'][push-1]
        h = plan['horizon']
        original = h['finalists'][h['selected']]
        alt = choose(plan)
        if not original['feasible'] or original['commands']!=plan['commands'] or original['peak_mm']>20.:
            raise ValueError('Inconsistent original choice')
        cases.append(dict(case=i,fork_index=push-1,push=push,selected=h['selected'],alternative=alt,
                          variation=variation(original,h['finalists'][alt]),
                          order=list(MODES if order%2==0 else MODES[::-1]),
                          hashes={s:digest(stem.with_suffix('.'+s)) for s in ('json','npz')}))
    return dict(split=split,cases=cases,protocol='V87',hz=240,stroke_budget=5,renders=6,
                model=digest(robot.MODEL),onset=digest(robot.ONSET),policy=digest(robot.POLICY),
                world=digest(robot.WORLD),travel=digest(robot.DRIVE))


def intervene(plan,mode,spec,start,goal):
    """Force one action. The continuation uses the original V84 closed-loop policy."""
    p = deepcopy(plan)
    h = p['horizon']
    if (mode not in MODES or h['selected']!=spec['selected'] or spec['fork_index']!=spec['push']-1
            or spec['alternative']!=choose(plan) or spec['alternative'] is None):
        raise ValueError('Unexpected intervention')
    if mode=='alternative':
        pick = spec['alternative']
        choice = h['finalists'][pick]
        bend = reach._routes(np.array(choice['path'][:1]),start,goal)[0]
        route = 'move' if choice['body'] else (
            'detour' if len(choice['commands'])>1 and bend>.010 else 'direct')
        h.update(selected=pick,route=route,**{k:choice[k] for k in ('body','q','risk','peak_mm')})
        p.update(commands=choice['commands'],predicted=choice['path'],cost_m=choice['cost_m'],
                 sigma_mm=choice['sigma_mm'])
        policy = servo.select('full',spec['fork_index'],p)
        p['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return p


def run(args):
    from budget_lab import branch_arm
    from bound_lab import planner
    from . import branch
    branch_arm.run(args,branch=branch,robot=robot,planner=planner,label='V87',origin='V84')
