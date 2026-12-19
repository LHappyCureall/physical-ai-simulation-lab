"""V34 paired Franka protocol. Fresh layouts with the V22 held-out geometry and materials."""
from pathlib import Path

from spatial_lab.robot import SPLITS as PREVIOUS, arm_layout, robot as _layouts


MODES = ('fast', 'fixed', 'adaptive', 'full')
V22_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/spatial/model/weights.npz'
V23_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/recursive/model/weights.npz'
V29_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/adjoint/model/weights.npz'
V32_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/shooting/push/weights.npz'
SPLITS = {key: (seed, *PREVIOUS[key][1:]) for key, seed in
          [('dev', 34061), ('low', 34062), ('high', 34063)]}


def robot(split):
    return _layouts(split, splits=SPLITS)
