"""Extract shared contact graphs from full-rate PhysX trajectories."""
import hashlib
import json
from pathlib import Path
import argparse
import numpy as np
from impact_lab.rollout import read, weights
from impact_lab.protocol import HZ, LIMIT, DRAG
from .protocol import SPLITS, sample
from .solver import build, proximity


def write_json(path, info):
    path.write_text(json.dumps(info, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')


def checked(root, split):
    path = root/f'{split}.npz'
    info = json.loads((root/'manifest.json').read_text())
    with path.open('rb') as raw:
        if (info['smoke'] or info['physics_hz'] != HZ or
                hashlib.file_digest(raw, 'sha256').hexdigest() != info['files'][path.name]['sha256']):
            raise ValueError('Wrong source archive')
    s, a, f = read(path)
    w, n, t = SPLITS[split]
    if s.shape != (w, t+1, n, 4) or not np.isfinite(s).all():
        raise ValueError('Expected complete finite states')
    init, attrs, actions = sample(split)
    np.testing.assert_allclose(s[:, 0], init, atol=2e-6)
    np.testing.assert_allclose(a, attrs, atol=1.e-7)
    for start in range(0, w, 48):
        np.testing.assert_allclose(f[start:start+48], actions[start:start+48], atol=1.e-6)
    return s, a, f


def shared(s, a, limit=LIMIT):
    """Count contacts by body, including wall normals as separate constraints."""
    w, t, n, _ = s.shape
    i, j = np.triu_indices(n, 1)
    pairs, walls = proximity(s[..., :2].astype(float).reshape(-1, n, 2),
                             a.astype(float).repeat(t, axis=0), limit)
    degree = pairs.astype('i') @ (np.eye(n, dtype='i')[i]+np.eye(n, dtype='i')[j])
    return ((degree+walls.sum(-1)) > 1).any(-1).reshape(w, t)


def extract(s, a, f, contact):
    idx = np.concatenate([shared(s[i:i+24, :-1], a[i:i+24]) for i in range(0, len(s), 24)])
    w, t = np.where(idx)
    y, z = s[w, t].astype(float), s[w, t+1].astype(float)
    free = (y[..., 2:]+f[w, t]/a[w, :, 0:1].astype(float)/HZ)*(1-DRAG/HZ)
    x, links, impulse, lift = build(y[..., :2], free, a[w], contact, HZ, LIMIT)
    delta = np.stack((z[..., 2:]-free, (z[..., :2]-y[..., :2])*HZ-free), -1)
    return dict(x=x, links=links, impulse=impulse, lift=lift, target=delta.reshape(len(w), -1, 2),
                world=w, tick=t)


def prepare(source, dest, base):
    dest.mkdir(exist_ok=False, parents=True)
    contact = weights(base)
    for key in ['val', 'train']:
        data = extract(*checked(source, key), contact)
        print(key, data['x'].shape, 'worlds', len(np.unique(data['world'])))
        np.savez_compressed(dest/f'{key}_graphs.npz', **data)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'dest', 'contact'):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    prepare(args.source, args.dest, args.contact)
