"""Fixed paired studies. No V36 development or test resets are reused."""
from functools import partial
from pathlib import Path

from spatial_lab.robot import SPLITS, arm_layout, robot

MODEL = Path(__file__).resolve().parents[1]/'reference/reach/learning/weights.npz'
BLOCKS = {
    'robot': (38061, ('v36', 'greedy', 'target', 'sequence')),
    'confirm': (38071, ('v36', 'sequence')),
    'extended': (38081, ('target', 'sequence')),
}


def budget(block):
    return 5 if block == 'extended' else 3


def protocol(block):
    seed, modes = BLOCKS[block]
    splits = {key: (seed+i, *SPLITS[key][1:]) for i, key in enumerate(('dev', 'low', 'high'))}
    return modes, splits, partial(robot, splits=splits)
