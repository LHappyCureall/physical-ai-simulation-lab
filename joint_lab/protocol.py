"""V12 deterministic mechanism and action splits. SI units, world-frame forces."""
import numpy as np
from scene_lab.motion_protocol import cases, rotation

HZ, STRIDE, PREFIX, HORIZON = 120, 6, 4, 40
SPLITS = dict(train=(2304, 2), val=(144, 4), test=(96, 9), shift=(96, 9), camera=(24, 9))
SEEDS = dict(train=120032, val=120057, test=120079, shift=120091, camera=120120)


def mechanisms(split, rng):
    if split == "camera":
        return [dict(m, drag=0.) for m in cases("test")]
    n = SPLITS[split][0]
    result = []
    for group in range(n//3):
        w = float(rng.uniform(.32, .46))
        yaw = float(rng.uniform(-.15, .15))
        center = rng.uniform(-.025, .025, 2)
        R = rotation(yaw)
        for sign in (0, -1, 1):
            row = dict(group=group, width=w, center=center.tolist(), yaw=yaw,
                       turn=sign, mass=float(rng.uniform(.80, 1.72)),
                       drag=float(rng.uniform(.15, 3.2)) if rng.random() < .80 else 0.)
            if sign:
                pivot = center + R @ [sign*(.5*w-rng.uniform(.01, .055)), 0.]
                row.update(kind="hinge", axis=None, pivot=pivot.tolist())
            else:
                angle = float(rng.uniform(-.32, .32))
                axis = R @ rotation(angle) @ [0., -1.]
                row.update(kind="slide", axis=axis.tolist(), pivot=None)
            result.append(row)
    rng.shuffle(result)
    return result


def sample(split):
    """All plans share a probe. The ninth evaluation plan is reserved for the goal."""
    rng, ctrl = map(np.random.default_rng, np.random.SeedSequence(SEEDS[split]).spawn(2))
    specs = mechanisms(split, rng)
    n, b = SPLITS[split]
    actions = np.empty((n, b, PREFIX+HORIZON, 2), np.float32)
    actions[:, :, :PREFIX] = (0., -3.6)
    if split == "shift":
        # Novel control pattern: paired reversals, half the dwell, and higher amplitude.
        pulses = ctrl.uniform(-5.5, 5.5, (n, b, 10, 2))
        actions[:, :, PREFIX:] = np.repeat(np.stack([pulses, -pulses], axis=3)
                                             .reshape(n, b, 20, 2), 2, axis=2)
    else:
        pulses = ctrl.uniform(-4., 4., (n, b, 10, 2))
        pulses[ctrl.random((n, b, 10)) < .15] = 0.
        actions[:, :, PREFIX:] = np.repeat(pulses, 4, axis=2)
    return specs, actions
