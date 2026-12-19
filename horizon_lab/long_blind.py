"""Blind CPU rollouts for the V40 post-training replication."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from implicit_lab.predict import inputs
from object_lab.protocol import SPLITS
from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.score import distance
from recursive_lab.pack import _digest, WEIGHTS
from sequence_lab.long_blind import forecast
from sequence_lab.long_cache import EXPERTS, fingerprints

KEY = 'h40blind'


def sources(root):
    return dict(source=_digest(root/f'data/{KEY}.npz'), encoder=_digest(WEIGHTS), **fingerprints())


def archive(root, name):
    if name not in EXPERTS:
        raise ValueError('Expected one frozen expert')
    path = root/f'predictions/{KEY}_{name}.npz'
    meta = read(path.with_suffix('.json'))
    worlds, n, seconds, seed = SPLITS[KEY]
    steps = worlds*seconds*60
    stats = meta['stats']
    if (meta['inputs'] != sources(root) or meta['seed'] != seed or meta['hz'] != 10
            or meta['method'] != name or meta['sha256'] != _digest(path)
            or stats['steps'] != steps or stats['solves'] != steps
            or not 0 <= stats['unconverged'] <= stats['loose'] <= steps):
        raise ValueError('Unverified expert forecast')
    with np.load(path, allow_pickle=False) as raw:
        x = raw['poses'].astype('d')
    if x.shape != (worlds, seconds*10, n, 7) or not np.isfinite(x).all():
        raise ValueError('Incorrect forecast')
    np.testing.assert_allclose(np.linalg.norm(x[..., 3:], axis=-1), 1., atol=2.e-5)
    return x, meta


def run(root, name, publish=False):
    torch.set_num_threads(1)
    path = root/f'predictions/{KEY}_{name}.npz'
    if publish and (path.exists() or path.with_suffix('.json').exists()):
        raise FileExistsError(path)
    initial, force, layout, _, z = inputs(root, KEY)
    pred, stats = forecast(initial, force, layout, z, name, 'cpu')
    if publish:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, poses=pred)
        save(path.with_suffix('.json'), dict(sha256=_digest(path), inputs=sources(root), method=name,
             seed=SPLITS[KEY][-1], hz=10, device='cpu', torch=str(torch.__version__), stats=stats))
    archived, meta = archive(root, name)
    compare(stats, meta['stats'], name)
    if any(x.max() > 1.e-3 for x in distance(archived, pred)):
        raise ValueError('Rollout mismatch')
    print(name, stats, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--method', choices=EXPERTS)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    for method in ((args.method,) if args.method else EXPERTS):
        run(args.root, method, args.publish)
