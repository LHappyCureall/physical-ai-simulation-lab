"""Deterministic SI initial conditions and force schedules, independent of PhysX."""
import numpy as np

HZ, LIMIT, DRAG = 120, .45, .06
RESTITUTION, WALL_E = (.55, .78, .94), .8
SPLITS = {"train": (1920, 4, 1200), "val": (96, 4, 1200), "test": (128, 4, 1200),
          "rapid": (128, 4, 1200), "crowded": (96, 6, 1200)}
SEED = dict(train=13411, val=13412, test=13413, rapid=13413, crowded=13414)
BLOCK = 48


def sample(split):
    """test/rapid are matched, changing only the order of pushes in each block."""
    w, n, ticks = SPLITS[split]
    rng = np.random.default_rng(SEED[split])
    state = np.zeros((w, n, 4), np.float32)
    attrs = np.stack((rng.uniform(.16, .36, (w, n)), rng.uniform(.041, .062, (w, n)),
                      rng.integers(3, size=(w, n))), axis=-1).astype(np.float32)
    for i in range(w):
        r = attrs[i, :, 1]
        angle = rng.uniform(-np.pi, np.pi)
        u = np.array([np.cos(angle), np.sin(angle)])
        v = np.array([-u[1], u[0]])
        p = state[i, :, :2]
        p[1] = rng.uniform(-.12, .12, 2)
        for j, sign in [(0, -1), (2, 1)]:
            p[j] = p[1] + sign * (r[1]+r[j]+rng.uniform(.025, .055))*u + rng.uniform(-.014, .014)*v
        state[i, 0, 2:] = rng.uniform(.85, 1.5)*u
        state[i, 1:3, 2:] = rng.uniform(-.05, .05, (2, 2))
        for j in range(3, n):
            for _ in range(1000):
                p[j] = rng.uniform(-.365, .365, 2)
                if np.all(np.linalg.norm(p[j]-p[:j], axis=-1) > r[j]+r[:j]+.015):
                    break
            else:
                raise RuntimeError("Placement failed")
            state[i, j, 2:] = rng.uniform(-.72, .72, 2)

    # One driven body per 400 ms. The weaker return stroke leaves residual momentum.
    rows = np.arange(w)
    actions = np.zeros((w, ticks, n, 2), np.float32)
    for start in range(0, ticks, BLOCK):
        active = rng.integers(n, size=w) if start else np.ones(w, int)
        theta = rng.uniform(-np.pi, np.pi, w)
        force = attrs[rows, active, 0]*rng.uniform(2.5, 5.5, w)
        vector = force[:, None]*np.stack((np.cos(theta), np.sin(theta)), axis=-1)
        period = rng.choice([6, 12, 24], size=w)
        if split in ("test", "crowded"):
            period[:] = 24
        if split == "rapid":
            period[:] = 3
        sign = np.where((np.arange(BLOCK)[None, :] // period[:, None]) % 2, -.55, 1.)
        actions[rows, start:start+BLOCK, active, :] = sign[..., None]*vector[:, None, :]
    return state, attrs, actions
