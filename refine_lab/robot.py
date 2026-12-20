"""Disjoint, paired reset schedules for the two V42 studies."""
from functools import partial
from pathlib import Path

from spatial_lab.robot import SPLITS, arm_layout, robot
from horizon_lab.robot import MODEL as EVENT, PRIOR

MODEL = Path(__file__).resolve().parents[1]/'reference/refine/learning/weights.npz'
UNIFORM = MODEL.with_name('uniform.npz')
BLOCKS = {'paired': (42061, 52, ('v38', 'full')),
          'ablate': (42071, 6, ('uniform', 'blind', 'coarse', 'full'))}
BUDGET = 5


def protocol(block):
    seed, count, modes = BLOCKS[block]
    splits = {k: (seed+i, count if i else 3, *SPLITS[k][2:])
              for i, k in enumerate(('dev', 'low', 'high'))}
    return modes, splits, partial(robot, splits=splits)
