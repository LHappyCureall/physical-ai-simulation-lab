"""V52 layouts. The two evaluation blocks never enter model selection."""
from functools import partial
from pathlib import Path

from spatial_lab.robot import SPLITS, arm_layout, robot
from passage_lab.robot import BUDGET, PRIOR, EVENT, VIABILITY, HARD, UNIFORM, MODEL as POLICY

ROOT = Path(__file__).resolve().parents[1]/'reference/continual'
MODEL = ROOT/'learning/weights.npz'
BLOCKS = {'paired': (52061, 54, ('v46','full')),
          'ablate': (52071, 4, ('noevent','norotation','noreplay','full'))}
ADAPT = {'explore': (50061, 8, ('explore',)), 'validation': (50071, 4, ('test',))}
TEST_BLOCKS = ('paired','ablate')


def protocol(block):
    seed, count, modes = (BLOCKS if block in BLOCKS else ADAPT)[block]
    splits = {k: (seed+i, count if i else 3, *SPLITS[k][2:])
              for i,k in enumerate(('dev','low','high'))}
    return modes,splits,partial(robot,splits=splits)


def independence():
    import sys
    from passage_lab.score import independence as check
    from return_lab import robot as old
    from discovery_lab import robot as v49
    this = sys.modules[__name__]
    return check(('v48',old,old.BLOCKS),('v49',v49,v49.PHASES),
                 ('v50',this,('explore','validation')),('v52',this,TEST_BLOCKS))
