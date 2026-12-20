"""Small independent follow-up to the V42 paired study."""
from functools import partial
from pathlib import Path

from spatial_lab.robot import SPLITS, arm_layout, robot
from refine_lab.robot import BUDGET, PRIOR, EVENT, MODEL as HARD, UNIFORM

MODEL = Path(__file__).resolve().parents[1]/'reference/steer/learning/weights.npz'
BLOCKS = {'pilot': (44071, 6, ('v42', 'novalue', 'fixed', 'full'))}


def protocol(block):
    seed, count, modes = BLOCKS[block]
    splits = {k: (seed+i, count if i else 3, *SPLITS[k][2:])
              for i, k in enumerate(('dev', 'low', 'high'))}
    return modes, splits, partial(robot, splits=splits)
