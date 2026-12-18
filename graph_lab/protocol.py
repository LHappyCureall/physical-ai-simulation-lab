"""Launch several neighbours into a common sphere at approximately the same tick."""
import numpy as np
from impact_lab.protocol import HZ, BLOCK, LIMIT

SPLITS = dict(train=(3072, 4, 1440), val=(144, 4, 1440), test=(128, 4, 1440),
              rapid=(128, 4, 1440), star=(96, 6, 1440))
SEEDS = dict(train=14001, val=14002, test=14003, rapid=14003, star=14004)


def sample(split):
    w, n, ticks = SPLITS[split]
    rng = np.random.default_rng(SEEDS[split])
    attrs = np.stack((rng.uniform(.16, .36, (w, n)), rng.uniform(.044, .055, (w, n)),
                      rng.integers(3, size=(w, n))), axis=-1).astype('f')
    state = np.empty((w, n, 4), 'f')
    for h in range(w):
        r = attrs[h, :, 1]
        k = (4 if n == 6 else (3 if h % 3 == 2 else 2))
        for _ in range(200):
            pivot = rng.uniform(-.09, .09, 2)
            theta = rng.uniform(-np.pi, np.pi)
            if k == 2:
                angles = np.array([-1, 1])*rng.uniform(.56, .82 if h % 3 == 0 else np.pi/2)
            else:
                angles = np.arange(k)*2*np.pi/k+rng.uniform(-.12, .12, k)
            normals = np.column_stack((np.cos(angles+theta), np.sin(angles+theta)))
            # For the fork, a moving central sphere strikes two slowly moving spheres.
            if h % 3 == 0 and k == 2:
                v0 = rng.uniform(.82, 1.55)*np.array([np.cos(theta), np.sin(theta)])
                v = rng.uniform(-.07, .07, (k, 2))
            else:
                v0 = rng.uniform(-.28, .28, 2)
                v = v0-rng.uniform(.45, 1.25, (k, 1))*normals+rng.uniform(-.1, .1, (k, 2))
            approach = ((v0-v)*normals).sum(1)
            steps = int(rng.integers(4, 11))
            gap = .001-approach/HZ*rng.uniform(.08, .90, k)
            p = state[h, :, :2]
            p[0] = pivot-v0*steps/HZ
            p[1:k+1] = pivot+(r[0]+r[1:k+1]+gap)[:, None]*normals-v*steps/HZ
            state[h, 0, 2:] = v0
            state[h, 1:k+1, 2:] = v
            for j in range(k+1, n):
                p[j] = rng.uniform(-.34, .34, 2)
                state[h, j, 2:] = rng.uniform(-.55, .55, 2)
            i, j = np.triu_indices(n, 1)
            if (np.all(np.linalg.norm(p[i]-p[j], axis=-1) > r[i]+r[j]+.0015)
                    and np.max(abs(p)+r[:, None]) < LIMIT):
                break
        else:
            raise RuntimeError('Could not place initial contacts')
    # Identical timing through the first shared collision for the matched four-ball cases.
    actions = np.zeros((w, ticks, n, 2), 'f')
    rows = np.arange(w)
    for t in range(0, ticks, BLOCK):
        body = rng.integers(n, size=w)
        theta = rng.uniform(-np.pi, np.pi, w)
        force = rng.uniform(2.5, 5.5, w)*attrs[rows, body, 0]
        vector = force[:, None]*np.column_stack((np.cos(theta), np.sin(theta)))
        period = rng.choice([6, 12, 24], size=w)
        if split in ('test', 'star'):
            period[:] = 24
        elif split == 'rapid':
            period[:] = 3
        sign = np.where(np.arange(BLOCK)[None, :]//period[:, None] % 2, -.55, 1.)
        actions[rows, t:t+BLOCK, body] = sign[..., None]*vector[:, None]
    # First 400 ms are unforced so the initial contact is matched exactly.
    actions[:, :BLOCK] = 0
    return state, attrs, actions
