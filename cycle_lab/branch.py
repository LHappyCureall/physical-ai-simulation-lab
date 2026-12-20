"""V71. Execute distinct fourth commands on all eligible V68 development failures."""
from copy import deepcopy

import numpy as np

from budget_lab.branch import MODES,advance,history
from fork_lab import robot
from object_lab.observations import digest
from passage_lab import servo
from pose_lab.audit import read
from reach_lab import planner as reach


DESIGN = {'low':((5,4),(13,4),(17,4)),
          'high':((2,4),(13,4),(16,4)),
          'west':((4,4),(6,4),(7,4),(16,4),(18,4),(19,4)),
          'east':((5,4),(8,4),(15,4),(20,4))}


def source(split,case):
    return robot.ROOT/'paired'/split/f'full-{case:03d}'


def variation(original,candidate):
    """Quantify an intervention on the first physical stroke, in the original stroke frame."""
    a,b = (np.asarray(r['commands'][0],float) for r in (original,candidate))
    u,v = a[2:4]-a[:2],b[2:4]-b[:2]
    lu,lv = np.linalg.norm(u),np.linalg.norm(v)
    if min(lu,lv)<=1.e-8 or not np.isfinite([a,b]).all():
        raise ValueError('Expected two finite nonzero strokes')
    angle = np.rad2deg(np.arctan2(abs(u[0]*v[1]-u[1]*v[0]),u@v))
    offset = abs((b[:2]-a[:2])@np.array([-u[1],u[0]]))/lu
    contrast = (.40*min(1.,angle/25.)+.35*min(1.,offset/.018)+.25*min(1.,abs(lu-lv)/.015))
    score = (candidate['value']+.25*candidate['reach']+.20*contrast
             -.015*max(0.,candidate['peak_mm']-16.))
    if not np.isfinite(score):
        raise ValueError('Invalid branch score')
    return dict(angle_deg=float(angle),lateral_mm=float(offset*1000),
                length_change_mm=float((lv-lu)*1000),contrast=float(contrast),score=float(score))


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
                          variation=variation(original,h['finalists'][alt]),
                          order=list(MODES if i%2==0 else MODES[::-1]),
                          hashes={s:digest(stem.with_suffix('.'+s)) for s in ('json','npz')}))
    return dict(split=split,cases=cases,protocol='V71',hz=240,stroke_budget=5,renders=6,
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
    from fork_lab import planner
    from . import branch
    branch_arm.run(args,branch=branch,robot=robot,planner=planner,label='V71',origin='V68')
