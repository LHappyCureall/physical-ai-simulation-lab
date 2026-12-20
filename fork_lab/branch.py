"""V65. Execute distinct fourth commands on all eligible V64 development failures."""
from copy import deepcopy

import numpy as np

from budget_lab.branch import MODES,advance,history
from clearance_lab import robot
from object_lab.observations import digest
from passage_lab import servo
from pose_lab.audit import read
from reach_lab import planner as reach


DESIGN = {'low':((3,4),(4,4),(11,4),(13,4)),
          'high':((11,4),(17,4)),
          'west':((4,4),(18,4)),
          'east':((2,4),(6,4),(11,4),(12,4),(18,4))}


def source(split,case):
    return robot.ROOT/'paired'/split/f'full-{case:03d}'


def choose(plan):
    """Prefer the strongest reach estimate among distinct, feasible first actions."""
    h = plan['horizon']
    pool = h['finalists']
    opts = [j for j,f in enumerate(pool) if f['feasible'] and f['peak_mm']<=20.
            and f['commands'][0]!=plan['commands'][0]]
    if not opts:
        return None
    return min(opts,key=lambda j:(-pool[j]['reach'],-pool[j]['value'],pool[j]['cost_m'],j))


def schedule(split):
    cases = []
    for i,(case,push) in enumerate(DESIGN[split]):
        if not 0<=case<22 or push!=4:
            raise ValueError('Only development cases and fourth pushes are allowed')
        stem = source(split,case)
        plan = read(stem.with_suffix('.json'))['plans'][3]
        h = plan['horizon']
        original = h['finalists'][h['selected']]
        alt = choose(plan)
        if (not original['feasible'] or original['commands']!=plan['commands']
                or original['peak_mm']>20. or alt is None):
            raise ValueError('Expected two distinct feasible fourth actions')
        cases.append(dict(case=case,fork_index=3,push=4,selected=h['selected'],alternative=alt,
                          order=list(MODES if i%2==0 else MODES[::-1]),
                          hashes={s:digest(stem.with_suffix('.'+s)) for s in ('json','npz')}))
    return dict(split=split,cases=cases,protocol='V65',hz=240,stroke_budget=5,renders=6,
                model=digest(robot.MODEL),onset=digest(robot.ONSET),policy=digest(robot.POLICY))


def intervene(plan,mode,spec,start,goal):
    """Force an archived decision. Keep the original scoring metadata for inspection."""
    p = deepcopy(plan)
    h = p['horizon']
    if (mode not in MODES or h['selected']!=spec['selected'] or spec['fork_index']!=3
            or spec['alternative']!=choose(plan) or spec['alternative'] is None):
        raise ValueError('Unexpected branch')
    if mode=='alternative':
        pick = spec['alternative']
        choice = h['finalists'][pick]
        bend = reach._routes(np.array(choice['path'][:1]),start,goal)[0]
        route = 'move' if choice['body'] else (
            'detour' if len(choice['commands'])>1 and bend>.010 else 'direct')
        h.update(selected=pick,route=route,**{k:choice[k] for k in ('body','q','risk','peak_mm')})
        p.update(commands=choice['commands'],predicted=choice['path'],cost_m=choice['cost_m'],
                 sigma_mm=choice['sigma_mm'])
        policy = servo.select('full',3,p)
        p['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return p


def run(args):
    from budget_lab import branch_arm
    from clearance_lab import planner
    from . import branch
    branch_arm.run(args,branch=branch,robot=robot,planner=planner,label='V65',origin='V64')
