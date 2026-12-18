"""V20 Panda layouts. Keep layout and hidden material draws out of planner inputs."""
import numpy as np

from object_lab.protocol import DEV, TEST
from pose_lab.protocol import yaw_quat, Z
from unified_lab.shapes import catalog, offsets


MODES = ('legacy', 'fixed', 'active', 'guard')
# Geometry indices put a previously neighboring piece in the target position.
# Keep the same permutation and target mass grid for the two friction cohorts.
SPLITS = {
    'dev': (20061, 3, .273, (DEV[1], DEV[2], DEV[0])),
    'low': (20062, 6, .137, (TEST[1], TEST[2], TEST[0])),
    'high': (20063, 6, .507, (TEST[1], TEST[2], TEST[0])),
}


def arm_layout(split):
    return tuple(offsets(catalog()[index]) for index in SPLITS[split][3])


def robot(split):
    """Generate disjoint starting poses with the same reachable goal range as V18."""
    seed, count, friction, _ = SPLITS[split]
    rng = np.random.default_rng(seed)
    masses = rng.permutation(np.linspace(.127, .323, count))
    rows = []
    for i, mass in enumerate(masses):
        start = np.array([rng.uniform(.433, .457), rng.uniform(-.028, .028)])
        goal = start + [rng.uniform(.121, .163), rng.uniform(-.021, .021)]
        sign = (-1)**i
        s = np.zeros((3, 7))
        s[0, :2] = start
        s[1, :2] = start + [rng.uniform(.144, .196), sign*rng.uniform(.042, .093)]
        s[2, :2] = start + [rng.uniform(.145, .213), -sign*rng.uniform(.093, .120)]
        s[:, 2] = Z+.0001
        s[:, 3:] = yaw_quat(rng.uniform(-np.pi, np.pi, 3))
        properties = np.array([[mass, friction], [.221, .241], [.256, .369]])
        rows.append((s, goal, properties))
    return rows
