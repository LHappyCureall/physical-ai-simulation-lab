"""Fresh matched Franka resets with held-out V22 geometries, friction and mass ranges."""
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from fidelity_lab.robot import V22_WEIGHTS, V23_WEIGHTS, V29_WEIGHTS, V32_WEIGHTS
from spatial_lab.robot import SPLITS as PREVIOUS, arm_layout, robot as _layouts


MODES = ('v34', 'reach', 'value', 'full')
CONFIRM_MODES = ('v34', 'full')
SPLITS = {key: (seed, *PREVIOUS[key][1:]) for key, seed in
          [('dev', 36061), ('low', 36062), ('high', 36063)]}
CONFIRM = {key: (seed, *PREVIOUS[key][1:]) for key, seed in
           [('dev', 36071), ('low', 36072), ('high', 36073)]}
LATERAL = {key: (seed, *PREVIOUS[key][1:]) for key, seed in
           [('dev', 36081), ('low', 36082), ('high', 36083)]}
V33_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/fidelity/model/weights.npz'


def robot(split):
    return _layouts(split, splits=SPLITS)


def confirm_robot(split):
    return _layouts(split, splits=CONFIRM)


def lateral_robot(split):
    """Rigidly rotate whole layouts, keeping distances and target clearance fixed."""
    result = []
    for i, (state, goal, props) in enumerate(_layouts(split, splits=LATERAL)):
        side = 1-2*(i % 2)
        turn = Rotation.from_euler('z', side*52., degrees=True)
        rot = turn.as_matrix()[:2, :2]
        start = state[0, :2].copy()
        anchor = np.array([start[0], -.030*side])
        state[:, :2] = anchor+(state[:, :2]-start)@rot.T
        state[:, 3:] = (turn*Rotation.from_quat(state[:, 3:])).as_quat()
        result.append((state, anchor+rot@(goal-start), props))
    return result


def protocol(confirm):
    if confirm == 'lateral':
        return ('v34', 'reach', 'full'), LATERAL, lateral_robot
    return (CONFIRM_MODES, CONFIRM, confirm_robot) if confirm else (MODES, SPLITS, robot)


def references(model):
    """Reference checkpoints used for the common probe, baseline and physical verifier."""
    paths = {'v22': V22_WEIGHTS, 'v23': V23_WEIGHTS, 'v29': V29_WEIGHTS,
             'v32': V32_WEIGHTS, 'v33': V33_WEIGHTS,
             'residual': Path(model).parent.parent/'residual/weights.npz'}
    return {k+'_sha256': hashlib.sha256(path.read_bytes()).hexdigest() for k, path in paths.items()}
