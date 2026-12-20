"""Frozen schedules. The main and ablation populations are disjoint."""
from functools import partial
from pathlib import Path

from spatial_lab.robot import SPLITS, arm_layout, robot
from steer_lab.robot import BUDGET, PRIOR, EVENT, MODEL as VIABILITY, HARD, UNIFORM

MODEL = Path(__file__).resolve().parents[1]/'reference/passage/learning/weights.npz'
BLOCKS = {'paired': (46061, 52, ('v38', 'full')),
          'ablate': (46071, 6, ('novalue', 'direct', 'fixed', 'full'))}


def protocol(block):
    seed, count, modes = BLOCKS[block]
    splits = {k: (seed+i, count if i else 3, *SPLITS[k][2:])
              for i, k in enumerate(('dev', 'low', 'high'))}
    return modes, splits, partial(robot, splits=splits)
