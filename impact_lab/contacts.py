"""Local graph edges. The learner sees material IDs, never the simulator's restitution."""
import argparse
from pathlib import Path
import numpy as np
from .protocol import HZ, DRAG, LIMIT

OFFSET, BOUNCE = .001, .03
MATERIAL = np.eye(4, dtype=np.float32)


def features(i, j, c, g):
    """Closing speed c and signed gap g/dt in m/s. Index 3 denotes a wall."""
    scale = np.maximum(np.maximum(abs(c), abs(g)), BOUNCE)
    return np.column_stack(((MATERIAL[i]+MATERIAL[j])*.5, c/scale, g/scale,
                            scale, g < 0)).astype('f'), scale


def extract(state, attrs, actions):
    """Extract isolated edge responses for supervision, including residual overlap."""
    w, t, n, _ = actions.shape
    p, v = state[:, :-1, :, :2], state[:, :-1, :, 2:]
    vf = (v + actions/attrs[:, None, :, 0:1]/HZ)*(1-DRAG/HZ)
    y = np.concatenate((state[:, 1:, :, 2:], (state[:, 1:, :, :2]-p)*HZ), -1)
    r = attrs[:, None, :, 1]
    i, j = np.triu_indices(n, 1)
    dp = p[:, :, i]-p[:, :, j]
    dist = np.linalg.norm(dp, axis=-1)
    gaps = dist-r[:, :, i]-r[:, :, j]
    wall = LIMIT-r[..., None]-abs(p)
    degree = (wall < OFFSET).sum(-1)
    for k, (a, b) in enumerate(zip(i, j)):
        degree[:, :, a] += gaps[:, :, k] < OFFSET
        degree[:, :, b] += gaps[:, :, k] < OFFSET
    records = []
    for is_wall in (False, True):
        if is_wall:
            h, l, a, axis = np.where((wall < OFFSET) & (degree[..., None] == 1))
            normal = -np.eye(2, dtype='f')[axis]*np.sign(p[h, l, a, axis])[:, None]
            g = wall[h, l, a, axis]*HZ
            code = np.full(len(h), 3, int)
            vel, obs = vf[h, l, a], y[h, l, a]
        else:
            h, l, k = np.where((gaps < OFFSET) & (degree[:, :, i] == 1) & (degree[:, :, j] == 1))
            a, b = i[k], j[k]
            normal = dp[h, l, k]/dist[h, l, k, None]
            g = gaps[h, l, k]*HZ
            code = attrs[h, b, 2].astype(int)
            vel = vf[h, l, a]-vf[h, l, b]
            obs = y[h, l, a]-y[h, l, b]
        c = -(normal*vel).sum(-1)
        keep = ((c > BOUNCE) & (c > g)) | ((c < 0) & (g < 0))
        x, scale = features(attrs[h, a, 2].astype(int), code, c, g)
        target = (obs.reshape(-1, 2, 2)*normal[:, None]).sum(-1)/scale[:, None]
        records.append(np.column_stack((x, target))[keep])
    return np.vstack(records)


def prepare(src, out):
    import hashlib
    import json
    out.mkdir(exist_ok=False, parents=True)
    meta = json.loads((src/'manifest.json').read_text())
    if meta['smoke'] or not (src/'complete.txt').exists():
        raise ValueError("Incomplete simulation")
    for key in ('train', 'val'):
        path = src/f'{key}.npz'
        with path.open('rb') as file:
            if hashlib.file_digest(file, 'sha256').hexdigest() != meta['files'][path.name]['sha256']:
                raise ValueError("Wrong simulation archive")
        with np.load(path) as data:
            s, a, f = (data[k] for k in ('state', 'attrs', 'actions'))
        edges = np.concatenate([extract(s[h:h+24], a[h:h+24], f[h:h+24])
                                for h in range(0, len(s), 24)])
        print(key, edges.shape, 'bounces', int((edges[:, 4] > 0).sum()))
        np.savez_compressed(out/f'{key}_edges.npz', edges=edges)
        del s, a, f


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    prepare(args.source, args.dest)
