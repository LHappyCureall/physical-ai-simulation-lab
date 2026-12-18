"""Reproducible inputs for the tumbling and tabletop contact experiments."""
import numpy as np
from .geometry import FLOOR, HEIGHT, HZ, MASS

SPLITS = dict(train=(2112, 720), val=(128, 720), test=(128, 720), tilt=(128, 720),
              armtrain=(6144, 120), armval=(192, 120), armtest=(192, 120), endurance=(8, 2880))
SEED = dict(train=15100, val=15101, test=15102, tilt=15103,
            armtrain=15200, armval=15201, armtest=15202, endurance=15104)
Z = FLOOR+HEIGHT/2


def yaw_quat(yaw):
    q = np.zeros(np.shape(yaw)+(4,), dtype=float)
    q[..., 2] = np.sin(yaw*.5)
    q[..., 3] = np.cos(yaw*.5)
    return q


def path(commands, seconds):
    """Half-cosine stroke followed by a vertical lift while holding final XY."""
    x0, y0, x1, y1, duration = np.moveaxis(np.asarray(commands), -1, 0)
    t = np.asarray(seconds)
    u = np.clip(t/duration, 0., 1.)
    a = .5-.5*np.cos(np.pi*u)
    v = np.clip((t-duration)/.16, 0., 1.)
    return np.stack((x0+(x1-x0)*a, y0+(y1-y0)*a, Z+(.19-Z)*v*v*(3-2*v)), axis=-1)


def commands_for(p, end, offset, side, duration):
    x, y = p[..., 0], p[..., 1]
    return np.stack(np.broadcast_arrays(x-.086, y+offset, x+end, y+offset+side, duration), -1)


def tabletop(split):
    w, _ = SPLITS[split]
    rng = np.random.default_rng(SEED[split])
    s = np.zeros((w, 3, 13), 'f')
    s[..., 2] = Z+.0001
    s[..., 3:7] = yaw_quat(rng.uniform(-np.pi, np.pi, (w, 3)))
    s[:, 1, 0] = rng.uniform(.105, .220, w)
    s[:, 1, 1] = rng.uniform(-.094, .094, w)
    s[:, 2, 0] = rng.uniform(.095, .215, w)
    s[:, 2, 1] = np.where(s[:, 1, 1] > 0., -1., 1.)*rng.uniform(.108, .16, w)
    cmd = commands_for(s[:, 0], rng.uniform(-.028, .052, w), rng.uniform(-.028, .028, w),
                       rng.uniform(-.034, .034, w), rng.choice([.34, .4, .46], w))
    return s, cmd


def sample(split):
    w, ticks = SPLITS[split]
    if split.startswith('arm'):
        s, cmd = tabletop(split)
        return s, path(cmd[:, None], np.arange(ticks+1)[None, :]/HZ).astype('f')
    rng = np.random.default_rng(SEED[split])
    s = np.zeros((w, 3, 13), 'f')
    theta = rng.uniform(-np.pi, np.pi, (w, 1)) + np.arange(3)[None, :]*2*np.pi/3
    u = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    s[..., :2] = u*rng.uniform(.102, .145, (w, 3, 1))
    s[..., 2] = rng.uniform(.196, .239, (w, 3))
    q = rng.normal(size=(w, 3, 4))
    s[..., 3:7] = q/np.linalg.norm(q, axis=-1, keepdims=True)
    s[..., 7:9] = -u*rng.uniform(.69, 1.16, (w, 3, 1))
    s[..., 9] = rng.uniform(-.15, .23, (w, 3))
    spin = 15 if split == 'tilt' else 7
    s[..., 10:] = rng.uniform(-spin, spin, (w, 3, 3))
    return s, np.broadcast_to(np.array([.65, 0., .5], 'f'), (w, ticks+1, 3)).copy()


def forces(split):
    w, ticks = SPLITS[split]
    f = np.zeros((w, ticks, 3, 3), 'f')
    if split.startswith('arm'):
        return f
    rng = np.random.default_rng(SEED[split]+700)
    for t in range(96, ticks-48, 108):
        # Two different bodies receive approximately opposing horizontal impulses.
        angle = rng.uniform(0, 2*np.pi, w)
        speed = rng.uniform(.46, 1.1, w)
        ids = rng.integers(3, size=w)
        for j in (0, 1):
            obj = (ids+j) % 3
            dv = np.column_stack((np.cos(angle)*speed*(-1)**j, np.sin(angle)*speed*(-1)**j,
                                  rng.uniform(.8, 1.95 if split != 'tilt' else 2.30, w)))
            f[np.arange(w), t:t+6, obj] = (MASS[obj, None]*dv*HZ/6)[:, None]
    return f
