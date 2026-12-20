"""Frozen schedules. The main and ablation populations are disjoint."""
from functools import partial
from pathlib import Path

from spatial_lab.robot import SPLITS, arm_layout, robot
from passage_lab.robot import BUDGET, PRIOR, EVENT, VIABILITY, HARD, UNIFORM, MODEL as POLICY

MODEL = Path(__file__).resolve().parents[1]/'reference/return/learning/weights.npz'
EXECUTED = MODEL.with_name('executed.npz')
BLOCKS = {'paired': (48061, 52, ('v46', 'full')),
          'ablate': (48071, 6, ('noback', 'nobranch', 'noadapt', 'full'))}


def protocol(block):
    seed, count, modes = BLOCKS[block]
    splits = {k: (seed+i, count if i else 3, *SPLITS[k][2:])
              for i, k in enumerate(('dev', 'low', 'high'))}
    return modes, splits, partial(robot, splits=splits)
