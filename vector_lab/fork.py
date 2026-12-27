"""V104. Restore held-out disagreements outside training, promotion and headline totals."""
import sys

from budget_lab.branch import advance, history
from object_lab.observations import digest
from pose_lab.audit import read
from . import robot
from tandem_lab.explore import MODES,DESIGN,intervene as restore
from .promotion import assets

ROOT = robot.ROOT/'forks'


def source(split,i):
    return robot.ROOT/'paired'/split/f'full-{i:03d}'


def intervene(plan,mode,spec,start,goal):
    result = restore(plan,mode,spec,start,goal)
    h = result['horizon']
    h['vector']['selected'] = h['finalists'][h['selected']]['generated']
    return result


def choices(plan):
    """Prioritize executable generator vs conventional contrasts, then object switches."""
    if not plan.get('commands'):
        return None
    h = plan['horizon']
    x = h['selected']
    a = h['finalists'][x]
    options = [(int(a['generated']==f['generated'])*(1+int(a['body']==f['body'])),
                f['cost_m'],x,j) for j,f in enumerate(h['finalists']) if f['feasible']
               and f['peak_mm']<=20. and f['commands'][0]!=a['commands'][0]]
    if options:
        rank,_,x,y = min(options)
        return rank,x,y


def schedule(split):
    candidates = []
    for i in range(robot.BLOCKS['paired'][1]):
        plans = read(source(split,i).with_suffix('.json'))['plans']
        item = choices(plans[1]) if len(plans)>1 else None
        if item:
            priority,x,y = item
            a,b = (plans[1]['horizon']['finalists'][j] for j in (x,y))
            candidates.append((priority,i,x,y,a['body']!=b['body'],b['cost_m']-a['cost_m']))
    if len(candidates)<3:
        raise ValueError('Too few held-out decisions')
    cases = []
    for j,(priority,i,x,y,switch,gap) in enumerate(sorted(candidates)[:3]):
        order = MODES if (j+DESIGN.index(split))%2==0 else MODES[::-1]
        hashes = {ext:digest(source(split,i).with_suffix('.'+ext)) for ext in ('json','npz')}
        cases.append(dict(case=i,fork_index=1,selected=x,alternative=y,order=list(order),
                          switch=switch,gap_mm=1000.*gap,generation_contrast=priority==0,hashes=hashes))
    return dict(split=split,models=assets(),cases=cases)


def run(args):
    from budget_lab import branch_arm
    from . import planner
    branch_arm.run(args,branch=sys.modules[__name__],robot=robot,planner=planner,
                   label='V104 check',origin='V104')


if __name__=='__main__':
    from argparse import ArgumentParser
    from . import planner, fork
    from tandem_lab import explore_audit
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    explore_audit.audit(ROOT,**vars(parser.parse_args()),branch=fork,controller=planner,bench=robot)
