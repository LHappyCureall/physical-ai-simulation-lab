"""V97. Choose pre-outcome contrasts at the first post-probe decision."""
from copy import deepcopy
import sys

import numpy as np

from budget_lab.branch import advance, history
from lateral_lab import planner,robot
from lateral_lab.fork import source, MODES, DESIGN
from lateral_lab.promotion import assets
from object_lab.observations import digest
from passage_lab import servo
from pose_lab.audit import read
from reach_lab import planner as reach

ROOT = robot.ROOT.parent/'tandem'/'explore'


def contrast(p):
    """Prefer an object switch, then minimize regret under the frozen physical ranking."""
    if not p.get('commands'):
        return None
    h = p['horizon']
    rows,x = h['finalists'],h['selected']
    f = rows[x]
    if not f['feasible'] or f['commands']!=p['commands']:
        raise ValueError('Cannot replay the selected plan')
    options = [(a['body']==f['body'],a['cost_m']-f['cost_m'],x,j)
               for j,a in enumerate(rows) if a['feasible'] and a['peak_mm']<=20.
               and a['commands'][0]!=p['commands'][0]]
    return min(options,default=None)


def schedule(split):
    # Preserve the final five starts per family for retention and historical evaluation.
    ranked = []
    for i in range(22):
        file = source(split,i)
        plans = read(file.with_suffix('.json'))['plans']
        choice = contrast(plans[1]) if len(plans)>1 else None
        if choice is not None:
            same,delta,x,y = choice
            ranked.append((same,delta,i,x,y))
    if len(ranked)<8:
        raise ValueError('Insufficient feasible contrasts')
    cases = []
    for j,(same,gap,i,x,y) in enumerate(sorted(ranked)[:8]):
        order = MODES if (j+DESIGN.index(split))%2==0 else MODES[::-1]
        hashes = {ext:digest(source(split,i).with_suffix('.'+ext)) for ext in ('json','npz')}
        cases.append(dict(case=i,fork_index=1,selected=x,alternative=y,order=list(order),
                          switch=not same,gap_mm=1000.*gap,hashes=hashes))
    return dict(split=split,models=assets(),cases=cases)


def intervene(plan,mode,spec,start,goal):
    if mode not in MODES or spec['fork_index']!=1:
        raise ValueError('Expected a second push intervention')
    p = deepcopy(plan)
    h = p['horizon']
    if h['selected']!=spec['selected']:
        raise ValueError('Wrong source action')
    if mode=='alternative':
        j = spec['alternative']
        f = h['finalists'][j]
        u = f['commands']
        if not f['feasible'] or f['peak_mm']>20. or np.array_equal(u[0],p['commands'][0]):
            raise ValueError('Invalid branch command')
        bend = reach._routes(np.array(f['path'][:1]),start,goal)[0]
        route = 'move' if f['body'] else ('detour' if len(u)>1 and bend>.010 else 'direct')
        h.update(selected=j,route=route,**{key:f[key] for key in ('body','q','risk','peak_mm')})
        p.update(commands=u,predicted=f['path'],cost_m=f['cost_m'],sigma_mm=f['sigma_mm'])
        policy = servo.select('full',1,p)
        p['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    p['forced_choice'] = mode
    return p


def run(args):
    from budget_lab import branch_arm
    branch_arm.run(args,branch=sys.modules[__name__],robot=robot,planner=planner,
                   label='V97 explore',origin='V96')
