"""V79. Restore each eligible V76 miss and vary its fourth action."""
from budget_lab.branch import MODES,advance,history
from cycle_lab.branch import choose,intervene,variation
from object_lab.observations import digest
from pose_lab.audit import read
from stage_lab import robot


DESIGN = {'low':((0,4),(2,4),(7,4),(14,4),(15,4),(19,4)),
          'high':((0,4),(2,4),(4,4),(6,4),(8,4),(11,4),(18,4)),
          'west':((6,4),(12,4),(13,4)),
          'east':((1,4),(13,4),(15,4),(19,4))}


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
    return dict(split=split,cases=cases,protocol='V79',hz=240,stroke_budget=5,renders=6,
                model=digest(robot.MODEL),onset=digest(robot.ONSET),policy=digest(robot.POLICY))


def run(args):
    from budget_lab import branch_arm
    from stage_lab import planner
    from . import branch
    branch_arm.run(args,branch=branch,robot=robot,planner=planner,label='V79',origin='V76')
