"""V83. Restore each eligible V80 miss and vary its fourth action."""
from budget_lab.branch import MODES,advance,history
from copy import deepcopy

import numpy as np
from cycle_lab.branch import variation as contrast
from passage_lab import servo
from reach_lab import planner as reach
from object_lab.observations import digest
from pose_lab.audit import read
from drive_lab import robot


DESIGN = {'low':((0,4),(4,4),(5,4),(20,4)),
          'high':((1,4),(5,4),(7,4),(8,4),(10,4)),
          'west':((0,4),(15,4),(19,4)),
          'east':((3,4),(5,4),(12,4),(21,4))}


def variation(original,candidate):
    """Reward change in direction and penalize high-risk tail motion."""
    row = contrast(original,candidate)
    upper = np.sort(np.asarray(candidate['raw_peaks_mm'])[:,0])[-2:].mean()
    turn = min(1.,row['angle_deg']/30.)
    penalty = .020*upper+8.*candidate['guard_cost_m']
    total = .5*candidate['value']+.2*candidate['reach']+.20*turn+.1*row['contrast']-penalty
    if not np.isfinite(total):
        raise ValueError('Invalid candidate risk or value')
    return dict(row,score=float(total),tail_mm=float(upper),penalty=float(penalty))


def choose(plan):
    """Choose a distinct feasible stroke with return, geometry and drift headroom in mind."""
    h = plan['horizon']
    pool = h['finalists']
    opts = [j for j,f in enumerate(pool) if f['feasible'] and f['peak_mm']<=20.
            and f['commands'][0]!=plan['commands'][0]]
    if not opts:
        return None
    ratings = {j:variation(pool[h['selected']],pool[j]) for j in opts}
    return min(opts,key=lambda j:(-ratings[j]['score'],pool[j]['cost_m'],j))


def source(split,case):
    return robot.ROOT/'paired'/split/f'full-{case:03d}'


def schedule(split):
    cases = []
    for order,(i,push) in enumerate(DESIGN[split]):
        if push!=4 or not 0<=i<22:
            raise ValueError('Require a fourth push from a development layout')
        stem = source(split,i)
        log = read(stem.with_suffix('.json'))
        plan = log['plans'][3]
        h = plan['horizon']
        original = h['finalists'][h['selected']]
        alt = choose(plan)
        if (alt is None or not original['feasible'] or original['commands']!=plan['commands']
                or original['peak_mm']>20. or len(log['actions']) not in (4,5)):
            raise ValueError('Missing an eligible fourth push pair')
        cases.append(dict(case=i,fork_index=3,push=4,selected=h['selected'],alternative=alt,
                          fifth_executed=len(log['actions'])==5,
                          variation=variation(original,h['finalists'][alt]),
                          order=list(MODES if order%2==0 else MODES[::-1]),
                          hashes={s:digest(stem.with_suffix('.'+s)) for s in ('json','npz')}))
    return dict(split=split,cases=cases,protocol='V83',hz=240,stroke_budget=5,renders=6,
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
    from drive_lab import planner
    from . import branch
    branch_arm.run(args,branch=branch,robot=robot,planner=planner,label='V83',origin='V80')
