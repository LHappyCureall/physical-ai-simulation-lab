"""V109. Query the uncertain contact alternatives of a frozen V108 policy."""
import sys

import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from anchor_lab import robot,planner
from tandem_lab.explore import DESIGN,MODES,history
from vector_lab.fork import intervene
from anchor_lab.fork import source,advance
from anchor_lab.promotion import assets

ROOT = robot.ROOT.parent/'rescue'/'explore'


def query(plan):
    if not plan.get('commands'):
        return None
    h = plan['horizon']
    x = h['selected']
    rows = h['finalists']
    a = rows[x]
    forecasts = h['tandem']['rows']
    options = []
    for j,b in enumerate(rows):
        if not b['feasible'] or b['peak_mm']>20. or b['commands'][0]==a['commands'][0]:
            continue
        p,q = (forecasts[k]['forecast'][0] for k in (x,j))
        gap = 1000.*(b['cost_m']-a['cost_m'])
        distance = np.linalg.norm(np.subtract(b['commands'][0][:4],a['commands'][0][:4]))
        switch = a['body']!=b['body']
        # Query a decision close to the old threshold. Within it seek a lower-drift
        # alternative or a different source of first contact. Never use future labels.
        utility = (2.*(p*(1.-p)+q*(1.-q))+.5*abs(p-q)+.4*switch+
                   .2*min(1.,distance/.040))/(1.+max(0.,gap)/15.)
        v = h['vector']
        utility += 1.5*max(0.,1.-abs(v['support']-v['cutoff'])/.15)
        utility += .5*v['fallback']
        utility += .6*(a['generated']!=b['generated'])+.55*np.clip((a['peak_mm']-b['peak_mm'])/10.,0.,1.)
        options.append((-float(utility),x,j,switch,gap))
    return min(options,default=None)


def schedule(split):
    excluded = {c['case'] for c in read(robot.ROOT/'forks'/split/'schedule.json')['cases']}
    ranked = []
    for i in sorted(set(range(22))-excluded):
        plans = read(source(split,i).with_suffix('.json'))['plans']
        choice = query(plans[1]) if len(plans)>1 else None
        if choice:
            ranked.append((*choice,i))
    if len(ranked)<6:
        raise ValueError('Insufficient independent query candidates')
    cases = []
    for j,(score,x,y,switch,gap,i) in enumerate(sorted(ranked)[:6]):
        order = MODES if (j+DESIGN.index(split))%2==0 else MODES[::-1]
        hashes = {ext:digest(source(split,i).with_suffix('.'+ext)) for ext in ('json','npz')}
        cases.append(dict(case=i,fork_index=1,selected=x,alternative=y,order=list(order),
                          switch=switch,gap_mm=gap,utility=-score,hashes=hashes))
    return dict(split=split,models=assets(),cases=cases)


def run(args):
    from budget_lab import branch_arm
    branch_arm.run(args,branch=sys.modules[__name__],robot=robot,planner=planner,
                   label='V109 explore',origin='V108')


if __name__=='__main__':
    from argparse import ArgumentParser
    from tandem_lab.explore_audit import audit
    from . import explore
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    audit(ROOT,**vars(parser.parse_args()),branch=explore,controller=planner,bench=robot)
