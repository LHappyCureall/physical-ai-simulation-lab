"""V22 Panda layouts for oblique encounters with a long, asymmetric neighbor."""
from pathlib import Path

import numpy as np

from object_lab.protocol import DEV, TEST
from pose_lab.protocol import yaw_quat, Z
from unified_lab.shapes import catalog, offsets


MODES = ('v20', 'neural', 'spatial', 'orient')
V20_WEIGHTS = Path(__file__).resolve().parents[1]/'reference/constrained/model/weights.npz'
# Target, near piece, far piece. Cohorts share the same mass grid and shape order.
SPLITS = {
    'dev': (22061, 3, .313, (DEV[2], DEV[4], DEV[1])),
    'low': (22062, 6, .187, (TEST[2], TEST[7], TEST[1])),
    'high': (22063, 6, .477, (TEST[2], TEST[7], TEST[1])),
}


def arm_layout(split):
    return tuple(offsets(catalog()[index]) for index in SPLITS[split][3])


def robot(split, *, splits=SPLITS):
    """The target's goal is XY only. Preserve identical resets across controllers."""
    seed, count, friction, _ = splits[split]
    rng = np.random.default_rng(seed)
    masses = rng.permutation(np.linspace(.132, .318, count))
    rows = []
    for i, mass in enumerate(masses):
        start = np.array([rng.uniform(.433, .457), rng.uniform(-.022, .022)])
        goal = start + [rng.uniform(.128, .161), rng.uniform(-.016, .016)]
        sign = (-1)**i
        s = np.zeros((3, 7))
        s[0, :2] = start
        # Alternate the near neighbor's side with a 40–61 mm lateral offset from the goal.
        s[1, :2] = [start[0]+rng.uniform(.135, .153), goal[1]+sign*rng.uniform(.040, .061)]
        s[2, :2] = start + [rng.uniform(.167, .197), -sign*rng.uniform(.097, .111)]
        s[:, 2] = Z+.0001
        s[:, 3:] = yaw_quat(rng.uniform(-np.pi, np.pi, 3))
        properties = np.array([[mass, friction], [.221, .241], [.256, .369]])
        rows.append((s, goal, properties))
    return rows
