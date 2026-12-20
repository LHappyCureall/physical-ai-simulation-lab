"""V46 validation-only calibration of a causal angular stabilizer."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from horizon_lab.long_model import principal
from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest
from .long_train import SEEDS, checkpoints, dataset, errors

GRID = (0., .25, .5, .75, .9, .98)


def filter_pose(q, x, gain, retention):
    """Carry a fraction of the last estimate during high disagreement.

    The most recent known force bin releases the filter for an applied impulse.
    The first orientation of each forecast is always the raw prediction.
    """
    if (q.ndim != 3 or not q.shape[1] or q.shape[-1] != 4 or gain.shape != q[..., :1].shape
            or x.ndim != 3 or x.shape[:2] != q.shape[:2] or x.shape[-1] < 9
            or not 0 <= retention < 1):
        raise ValueError('Invalid orientation sequence or retention')
    if retention == 0.:
        return q
    force = x[..., 6:9].norm(dim=-1, keepdim=True)
    alpha = retention*gain/(1.+force)
    # Canonicalize first so that both signs yield the same orientation at a pi tie.
    proposals = principal(q)
    out = [proposals[:, 0]]
    for t in range(1, q.shape[1]):
        step = proposals[:, t]
        previous = out[-1]
        aligned = torch.where((step*previous).sum(-1, keepdim=True) < 0., -step, step)
        out.append(torch.nn.functional.normalize(torch.lerp(aligned, previous, alpha[:, t]), dim=-1))
    return torch.stack(out, 1)


def verify(root):
    info = read(root/'filter.json')
    rows = info['validation']
    if (info['training'] != _digest(root/'training.json') or info['split'] != 'i27val'
            or [r['retention'] for r in rows] != list(GRID)
            or not np.isfinite([r['objective'] for r in rows]).all()
            or min(rows, key=lambda r: r['objective'])['retention'] != info['selected']):
        raise ValueError('Incorrect temporal calibration')
    return info['selected']


@torch.no_grad()
def calibrate(cache, root, publish=False):
    torch.set_num_threads(1)
    path = root/'filter.json'
    if publish and path.exists():
        raise FileExistsError(path)
    models = checkpoints(root)
    x, base, gain, truth, events = dataset(cache)[1]
    preds = [models[f'weighted_{seed}'](x, base, gain)[0] for seed in SEEDS]
    stats = []
    for retention in GRID:
        samples = []
        for q in preds:
            angle, change = errors(filter_pose(q, x, gain, retention), truth)
            samples.append([float(torch.rad2deg(v).mean()) for v in (angle, angle[events], change)])
        mean, repeat, inc = np.mean(samples, axis=0)
        stats.append(dict(retention=retention, deg=mean, repeated_deg=repeat, change_deg=inc,
                          objective=.5*mean+.5*repeat+inc))
        print(stats[-1], flush=True)
    info = dict(validation=stats, training=_digest(root/'training.json'), split='i27val',
                selected=min(stats, key=lambda r: r['objective'])['retention'])
    if publish:
        save(path, info)
    else:
        compare(info, read(path), 'temporal calibration')
    verify(root)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    calibrate(args.cache, args.root, args.publish)
