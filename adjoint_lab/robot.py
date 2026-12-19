"""V30 paired Franka protocol. Fresh layouts with the V22 held-out geometry and materials."""
from pathlib import Path

from spatial_lab.robot import SPLITS as PREVIOUS, arm_layout, robot as _layouts


MODES = ('cpu', 'target', 'gpu', 'adjoint')
V22_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/spatial/model/weights.npz'
V23_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/recursive/model/weights.npz'
SPLITS = {key: (seed, *PREVIOUS[key][1:]) for key, seed in
          [('dev', 30061), ('low', 30062), ('high', 30063)]}


def robot(split):
    return _layouts(split, splits=SPLITS)
