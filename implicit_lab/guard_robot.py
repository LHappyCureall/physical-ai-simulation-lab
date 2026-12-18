"""V26 confirmation with untouched layout seeds. Shape and material grids are shared."""
from .robot import V22_WEIGHTS, arm_layout, SPLITS as ORIGINAL
from spatial_lab.robot import robot as layouts

MODES = ('v24','risk','guard')
SPLITS = {k: (seed, *ORIGINAL[k][1:]) for k,seed in [('dev',26071),('low',26072),('high',26073)]}


def robot(split):
    return layouts(split,splits=SPLITS)
