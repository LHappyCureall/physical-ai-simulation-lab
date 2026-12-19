"""Independent V40 resets with a predeclared paired ablation block."""
from functools import partial
from pathlib import Path

from spatial_lab.robot import SPLITS, arm_layout, robot
from sequence_lab.robot import MODEL as PRIOR

MODEL = Path(__file__).resolve().parents[1]/'reference/horizon/learning/weights.npz'
BLOCKS = {'paired': (40061, 6, ('v38', 'short', 'physics', 'full')),
          'holdout': (40071, 48, ('full',))}
# A follow-up experiment, kept outside the frozen 108-layout population.
RESERVE = (40101, 6, ('full', 'reserve'))
BUDGET = 5


def protocol(block):
    base, count, modes = RESERVE if block == 'reserve' else BLOCKS[block]
    splits = {k: (base+i, count if i else 3, *SPLITS[k][2:])
              for i, k in enumerate(('dev', 'low', 'high'))}
    return modes, splits, partial(robot, splits=splits)


def budget(block):
    if block not in BLOCKS and block != 'reserve':
        raise ValueError(block)
    return BUDGET
