"""Historical paired Franka executions for remaining-budget supervision."""
from dataclasses import dataclass

import numpy as np

from anchor_lab import robot as v108
from budget_lab.train import returns
from pose_lab.audit import read
from rescue_lab import robot as v112
from tandem_lab import robot as v100
from tandem_lab.learn_data import HISTORY,SPLITS,load,partition,v96
from vector_lab import robot as v104
from . import reach


COHORTS = ((*HISTORY,v96.v84,v96.v88,v96.v92),(v96,v100,v104),(v108,v112))


@dataclass
class Row:
    layout: tuple
    wave: int
    arm: str
    push: int
    issued: bool
    conditional: bool
    x: np.ndarray
    y: np.ndarray


def targets(z,j):
    state,ticks,goal = (z[k] for k in ('state','ticks','goal'))
    reward,success,_ = returns(state,ticks,goal)
    if not 2<=j<=3 or not j<=len(reward)==len(z['actions'])<=5:
        raise ValueError('Invalid remaining action count')
    k = min(j+1,len(reward))
    distances = np.linalg.norm(state[ticks,0,:2].astype(float)-goal,axis=1)*1000.
    prefix = state[:ticks[k]+1,1:,:2].astype(float)
    unsafe = np.linalg.norm(prefix-prefix[0],axis=-1).max()>.020
    progress = distances[j]-distances[k]
    behind = progress<max(0.,distances[j]-10.)/(5-j)
    return np.array([float(success),max(0.,distances[-1]-10.),progress,float(unsafe or behind)])


def examples(log,z,layout,wave,mode):
    if (log['split'],log['case'],log['mode'])!=(*layout[1:],mode):
        raise ValueError('Wrong capture identity')
    n = len(z['actions'])
    if len(z['observed'])!=n+1 or len(log['plans']) not in (n,n+1):
        raise ValueError('Incomplete observation stream')
    for j in range(2,min(len(log['plans']),4)):
        plan = log['plans'][j]
        # Early exits before material inference never enter this policy.
        if plan.get('estimated_friction') is None:
            if j<n:
                raise ValueError('Missing execution friction')
            continue
        y = targets(z,j)
        args = z['observed'][j],z['observed'][0],z['goal'],5-j,plan['estimated_friction']
        info = layout,wave,mode,j+1,j<n
        yield Row(*info,False,reach.features(*args)[0],y)
        if j<n:
            h = plan['horizon']
            f = h['finalists'][h['selected']]
            if not f['feasible'] or not np.allclose(z['actions'][j],f['commands'][0],atol=1.e-8,rtol=0.):
                raise ValueError('Unverified execution')
            after = np.asarray(f['path'][:1])
            yield Row(*info,True,reach.features(*args,after)[0],y)


def build():
    rows,inputs = [],{}
    for wave,cohorts in enumerate(COHORTS):
        for cohort in cohorts:
            base = cohort.ROOT
            expected = read(base/'scores/sources.json')
            for split in SPLITS:
                for i in range(27):
                    for mode in ('v46','full'):
                        stem = base/f'paired/{split}/{mode}-{i:03d}'
                        log,z = load(stem,inputs,base,expected)
                        rows.extend(examples(log,z,(base.name,split,i),wave,mode))
    return rows,inputs


def arrays(rows):
    x = np.array([r.x for r in rows])
    y = np.array([r.y for r in rows])/reach.SCALE
    wave = np.array([r.wave for r in rows])
    split = np.array([partition(r.layout[2]) for r in rows])
    return x,y,wave,split
