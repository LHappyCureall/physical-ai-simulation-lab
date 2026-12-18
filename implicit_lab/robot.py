"""V26 paired Franka protocol. Fresh layouts with the V22 held-out geometry and materials."""
from pathlib import Path

from spatial_lab.robot import SPLITS as PREVIOUS, arm_layout, robot as _layouts


MODES = ('v22', 'v24', 'expected', 'risk')
V22_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/spatial/model/weights.npz'
SPLITS = {key: (seed, *PREVIOUS[key][1:]) for key, seed in
          [('dev', 26061), ('low', 26062), ('high', 26063)]}


def robot(split):
    return _layouts(split, splits=SPLITS)
