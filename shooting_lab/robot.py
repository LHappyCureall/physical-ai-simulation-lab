"""V32 paired Franka protocol. Fresh layouts with the V22 held-out geometry and materials."""
from pathlib import Path

from spatial_lab.robot import SPLITS as PREVIOUS, arm_layout, robot as _layouts


MODES = ('joint', 'cold', 'warm', 'pre', 'full')
V22_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/spatial/model/weights.npz'
V23_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/recursive/model/weights.npz'
V29_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/adjoint/model/weights.npz'
SPLITS = {key: (seed, *PREVIOUS[key][1:]) for key, seed in
          [('dev', 32061), ('low', 32062), ('high', 32063)]}


def robot(split):
    return _layouts(split, splits=SPLITS)
