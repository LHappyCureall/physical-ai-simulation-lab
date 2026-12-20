"""Frozen cross-scene split. Hidden properties and catalog IDs never enter MPC."""
from functools import partial
from pathlib import Path

from spatial_lab.robot import SPLITS, robot
from passage_lab.robot import BUDGET, PRIOR, EVENT, VIABILITY, HARD, UNIFORM, MODEL as POLICY
from unified_lab.shapes import catalog, offsets

ROOT = Path(__file__).resolve().parents[1]/'reference/terminal'
MODEL = ROOT/'learning/weights.npz'
ONSET = ROOT/'onset/weights.npz'
BLOCKS = {'paired': (56061, 54, ('v46','full')),
          'ablate': (56071, 4, ('noback','noonset','uniform','noupdate','full'))}
ADAPT = {'round1': (55061, 6, ('explore',)), 'round2': (55071, 6, ('explore',)),
         'validation': (55081, 4, ('test',))}
TEST_BLOCKS = tuple(BLOCKS)
QUALIFY = {'qualify': (55091, 4, ('v46','full'))}
# Target friction and three tile footprints. Evaluation targets come from the
# V17 held-out pool and have never been target pieces in the V38–52 tables.
SCENES = {
    'round1': ((.161, (11,3,39)), (.439, (32,5,21))),
    'round2': ((.227, (21,39,11)), (.515, (3,32,5))),
    'validation': ((.205, (8,6,14)), (.457, (25,26,30))),
    'test': ((.173, (9,54,10)), (.493, (13,2,4))),
}


def arm_layout(split, block='paired'):
    ids = protocol(block)[1][split][3]
    return tuple(offsets(catalog()[i]) for i in ids)


def protocol(block):
    seed, count, modes = {**ADAPT, **BLOCKS, **QUALIFY}[block]
    scenes = SCENES['test' if block in BLOCKS else 'validation' if block in QUALIFY else block]
    splits = {'dev': (seed, 3, *SPLITS['dev'][2:])}
    for i, split in enumerate(('low','high')):
        splits[split] = (seed+i+1, count, *scenes[i])
    return modes,splits,partial(robot,splits=splits)


def independence():
    import sys
    from passage_lab.score import independence as check
    from return_lab import robot as old
    from discovery_lab import robot as v49
    from continual_lab import robot as prior
    this = sys.modules[__name__]
    return check(('v48',old,old.BLOCKS),('v49',v49,v49.PHASES),
                 ('v50',prior,prior.ADAPT),('v52',prior,prior.BLOCKS),
                 ('v55',this,ADAPT),('v55_gate',this,QUALIFY),('v56',this,BLOCKS))
