"""V11. Controlled interventions on visually matched mechanisms, SI units."""
import numpy as np

HZ, Z, HEIGHT, THICKNESS, MASS = 120, .24, .28, .022, 1.1
TAG_OFFSET, TAG_X = -.012, .35
SNAPS = (0, 6, 12, 18, 24)
FRAMES = 73
WIDTH_PX, HEIGHT_PX, FOCAL = 480, 320, 460.
VARIANTS = ("truth", "static", "short", "active", "identified")
GROUPS = {"dev": 2, "test": 8}
SEEDS = {"dev": 411021, "test": 411129}


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def cases(split):
    """The evaluator owns these parameters. Each triplet has identical visible geometry."""
    rng = np.random.default_rng(SEEDS[split])
    rows = []
    for group in range(GROUPS[split]):
        w = float(rng.uniform(.32, .46))
        yaw = float(rng.uniform(-.14, .14))
        center = rng.uniform(-.023, .023, 2)
        R = rotation(yaw)
        base = dict(width=w, yaw=yaw, center=center.tolist(), group=group)
        angle = float(rng.uniform(.10, .31) * rng.choice([-1, 1]))
        axis = R @ rotation(angle) @ [0., -1.]
        rows.append(dict(base, kind="slide", axis=axis.tolist(), pivot=None, turn=0))
        for sign in (-1, 1):
            x = sign * (.5*w - rng.uniform(.01, .055))
            pivot = center + R @ [x, 0.]
            rows.append(dict(base, kind="hinge", axis=None, pivot=pivot.tolist(), turn=sign))
    rng.shuffle(rows)
    for row in rows:
        row["mass"] = float(rng.uniform(.85, 1.65))
    return rows


def force(tick, probe):
    """Zero-based tick. Global force at the mass centre. No drive or pose writes."""
    if probe:
        return (0., -3.6, 0.)
    scale = 1. if tick < 30 else (-1. if tick < 60 else 0.)
    return (1.5*scale, -4.*scale, 0.)


def markers(pose, width):
    """XY of the two painted tags for evaluation only. Pose is XYZ + XYZW."""
    x, y, z, w = np.moveaxis(np.asarray(pose)[..., 3:7], -1, 0)
    local = np.array([[-TAG_X*width, TAG_OFFSET], [TAG_X*width, TAG_OFFSET]])
    right = np.stack([1-2*(y*y+z*z), 2*(x*y+z*w)], axis=-1)
    back = np.stack([2*(x*y-z*w), 1-2*(x*x+z*z)], axis=-1)
    return (pose[..., None, :2] + right[..., None, :]*local[:, :1]
            + back[..., None, :]*local[:, 1:])


def label(model):
    if model["kind"] != "hinge":
        return model["kind"]
    local = rotation(model["yaw"]).T @ (np.array(model["pivot"]) - model["center"])
    return "left" if local[0] < 0 else "right"
