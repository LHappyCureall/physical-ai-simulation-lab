"""Fresh fixed V49 layouts with distinct exploration and assessment seeds."""
from functools import partial

from object_lab.observations import digest
from passage_lab import robot as v46
from reach_lab.robot import references
from spatial_lab.robot import SPLITS, robot


SPLIT = ('low','high')
PHASES = {'explore':(49061,8), 'test':(49071,6)}
BUDGET = v46.BUDGET
MODEL = v46.MODEL


def protocol(phase):
    seed,n = PHASES[phase]
    groups = {s:(seed+i,n,*SPLITS[s][2:]) for i,s in enumerate(SPLIT,1)}
    return (phase,),groups,partial(robot,splits=groups)


def layouts(phase,split):
    return protocol(phase)[2](split)


def schedule(split, *, passive=False):
    phases = {'explore':PHASES['explore']} if passive else PHASES
    checkpoints = dict(model=MODEL,prior=v46.PRIOR,hard=v46.HARD,uniform=v46.UNIFORM,
                       event=v46.EVENT,viability=v46.VIABILITY)
    return dict(protocol='V49-passive' if passive else 'V49',split=split,hz=240,renders=6,stroke_budget=BUDGET,
                seeds={p:protocol(p)[1][split][0] for p in phases},
                recordings=[f'{p}-{i:03d}' for p,(_,n) in phases.items() for i in range(n)],
                checkpoints={**{k:digest(v) for k,v in checkpoints.items()},**references(v46.PRIOR)})


def independence():
    import sys
    from return_lab import robot as v48
    from passage_lab.score import independence as check
    return check(('v48',v48,v48.BLOCKS),('v49',sys.modules[__name__],PHASES))
