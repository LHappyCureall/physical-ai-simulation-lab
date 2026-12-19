"""V34 paired Franka protocol. Fresh layouts with the V22 held-out geometry and materials."""
from pathlib import Path

from spatial_lab.robot import SPLITS as PREVIOUS, arm_layout, robot as _layouts


MODES = ('fast', 'fixed', 'adaptive', 'full')
MORE = ('full', 'wide')
FINAL = ('full', 'refit')
V22_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/spatial/model/weights.npz'
V23_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/recursive/model/weights.npz'
V29_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/adjoint/model/weights.npz'
V32_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/shooting/push/weights.npz'
SPLITS = {key: (seed, *PREVIOUS[key][1:]) for key, seed in
          [('dev', 34061), ('low', 34062), ('high', 34063)]}
FOLLOWUP = {key: (seed, *PREVIOUS[key][1:]) for key, seed in
            [('dev', 34071), ('low', 34072), ('high', 34073)]}
REFIT = {key: (seed, *PREVIOUS[key][1:]) for key, seed in
         [('dev', 34081), ('low', 34082), ('high', 34083)]}


def refit_robot(split):
    return _layouts(split, splits=REFIT)


def followup_robot(split):
    return _layouts(split, splits=FOLLOWUP)


def robot(split):
    return _layouts(split, splits=SPLITS)
