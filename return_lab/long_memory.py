"""V48 causal rotation memory, calibrated only on the 24 development worlds."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from horizon_lab.long_model import principal
from object_lab.score import save
from passage_lab.long_filter import verify as prior_filter
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest
from .long_train import PRIOR, SEEDS, checkpoints, dataset, errors

# Zero disables accumulated uncertainty and recovers the V46 filter.
GRID = (0., 1., 3., 6., 12., 24.)
MIN_UPDATE = .02


def confidence(x, horizon):
    """Cumulative disagreement exposure in seconds since the last real observation."""
    if horizon not in GRID or x.ndim != 3 or x.shape[-1] != 56:
        raise ValueError('Invalid spin features or calibration candidate')
    if horizon == 0.:
        return torch.ones_like(x[..., :1])
    diff = (x[..., 44:47]-x[..., 47:50]).norm(dim=-1, keepdim=True)
    angle = x[..., 9:12].norm(dim=-1, keepdim=True)/.7
    exposure = .1*(angle.square().clamp_max(1.)+diff.clamp_max(1.)).cumsum(1)
    return MIN_UPDATE+(1.-MIN_UPDATE)*torch.exp(-exposure/horizon)


def stabilize(q, x, gain, horizon, retention):
    """Short-arc causal interpolation. The same two experts keep evolving."""
    if gain.shape != q[..., :1].shape or q.shape != (*x.shape[:2], 4):
        raise ValueError('Incomplete angular estimate')
    weight = confidence(x, horizon)
    alpha = retention*gain/(1.+x[..., 6:9].norm(dim=-1, keepdim=True))
    carry = 1.-weight*(1.-alpha)
    proposals = principal(q)
    out = [proposals[:, 0]]
    for t in range(1, q.shape[1]):
        step, previous = proposals[:, t], out[-1]
        aligned = torch.where((step*previous).sum(-1, keepdim=True) < 0., -step, step)
        out.append(normalize(torch.lerp(aligned, previous, carry[:, t]), dim=-1))
    return torch.stack(out, 1)


def verify(root):
    info = read(root/'memory.json')
    rows = info['validation']
    if (info['training'] != _digest(root/'training.json') or info['split'] != 'i27val'
            or info['retention'] != prior_filter(PRIOR) or info['min_update'] != MIN_UPDATE
            or [r['seconds'] for r in rows] != list(GRID)
            or not np.isfinite([v for r in rows for v in r.values()]).all()
            or min(rows, key=lambda r: r['objective'])['seconds'] != info['selected']):
        raise ValueError('Incorrect temporal calibration')
    return info['selected'], info['retention']


@torch.no_grad()
def calibrate(cache, root, publish=False):
    torch.set_num_threads(1)
    path = root/'memory.json'
    if publish and path.exists():
        raise FileExistsError(path)
    models = checkpoints(root)
    x, base, gain, truth, repeat, *_ = dataset(cache)[1]
    paths = [models[f'momentum_{seed}'](x, base, gain)[0] for seed in SEEDS]
    retention = prior_filter(PRIOR)
    stats = []
    for seconds in GRID:
        samples = []
        for q in paths:
            angle, change = errors(stabilize(q, x, gain, seconds, retention), truth)
            samples.append([float(torch.rad2deg(v).mean()) for v in
                            (angle, angle[repeat], angle[:, -60:], change)])
        mean, event, tail, inc = np.mean(samples, axis=0)
        # Select on pose errors alone. Holding a fixed rotation can score well
        # on average increments when most frames have little motion.
        stats.append(dict(seconds=seconds, angle_deg=mean, repeat_deg=event, final_six_deg=tail,
                          increment_deg=inc, objective=.5*mean+.25*event+.25*tail))
        print(stats[-1], flush=True)
    info = dict(validation=stats, training=_digest(root/'training.json'), split='i27val',
                retention=retention, min_update=MIN_UPDATE,
                selected=min(stats, key=lambda r: r['objective'])['seconds'])
    if publish:
        save(path, info)
    else:
        compare(info, read(path), 'V48 memory')
    verify(root)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    calibrate(args.cache, args.root, args.publish)
