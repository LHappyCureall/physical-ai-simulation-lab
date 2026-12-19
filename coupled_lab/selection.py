"""Audit V27 training shards, paired checkpoint choices and CPU validation metrics."""
from pathlib import Path

import numpy as np
import torch

from pose_lab.audit import read
from recursive_lab.engine import mv, transform
from recursive_lab.model import network
from recursive_lab.pack import load
from recursive_lab.train import dataset
from .engine import Engine


RUNS = {'model': (2., .012), 'control': (1., .004)}
METRICS = ('mm', 'deg', 'spin')


def _checkpoint(path, rotation, spin):
    trace = read(path/'train.json')
    expected = dict(seed=27028, rotation_weight=rotation, spin_weight=spin, dt=1/60, horizon=6, streams=48, crops=80, reset=False,
                    train_worlds=192, seconds=72, steps=2880, parameters=2516,
                    selection='200 ms validation mm + degrees + rad/s')
    for field, value in expected.items():
        if trace.get(field) != value:
            raise ValueError(f'{path.name}: unexpected {field}')
    history = trace['history']
    steps = sorted(set(range(144, 2881, 144)) | {100, 500, 1000, 2000})
    if [x['step'] for x in history] != steps:
        raise ValueError(f'{path.name}: incomplete validation history')
    for row in history:
        decays = sum(row['step'] >= k for k in (int(2880*f) for f in (.4, .7, .9)))
        if row['rate'] != float(np.float32(.0015*.25**decays)):
            raise ValueError(f'{path.name}: unexpected learning rate')
        metrics = np.array([row[k] for k in METRICS], dtype=np.float32)
        if (not np.isfinite(metrics).all() or (metrics < 0).any()
                or row['score'] != float(metrics.sum(dtype=np.float32))):
            raise ValueError(f"{path.name}: invalid score at step {row['step']}")
    best = min(history, key=lambda row: row['score'])
    if trace['selected'] != best['step']:
        raise ValueError(f'{path.name}: checkpoint does not minimize the validation score')
    with np.load(path/'weights.npz', allow_pickle=False) as archive:
        weights = dict(archive)
        if (len(weights) != len(archive.files)
                or sum(x.size for x in weights.values()) != trace['parameters']
                or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in weights.values())):
            raise ValueError(f'{path.name}: invalid parameters')
    # network() also enforces parameter names and the shape of every tensor.
    return network(weights).float(), best


@torch.no_grad()
def selection(root):
    """Replay the selected checkpoint of each loss on the same 264 validation windows."""
    root = Path(root)
    torch.set_num_threads(1)
    train = root/'training'
    if set(read(train/'manifest.json')['splits']) != {'i27train', 'i27val'}:
        raise ValueError('Unexpected V27 training splits')
    # Both calls validate shard digests, ordering, encoder, IDs and command sequences.
    load(train, 'i27train')
    val, dev, events = dataset(train, 'i27val', 'cpu')
    if val[4].shape != (24, 4320, 4, 3) or len(events) < 240:
        raise ValueError('Unexpected V27 validation set')
    hits = events[torch.linspace(0, len(events)-1, 240).long()]
    rows = torch.cat((torch.arange(24), hits[:, 0]))
    ticks = torch.cat((torch.zeros(24, dtype=torch.long), (hits[:, 1]-2).clamp(0, 4320-12)))
    shape = tuple(x[rows] for x in dev)
    p, R, v, omega = (x[rows, ticks] for x in val[:4])
    initial = p, R, v, mv(transform(R, shape[-2]), omega)
    engine = Engine(4, 'cpu')
    for name, coeff in RUNS.items():
        net, best = _checkpoint(root/name, *coeff)
        state = initial
        for k in range(12):
            state = engine.step(state, val[4][rows, ticks+k], shape, net)
        pos, rot, _, momentum = state
        mm = 1000*(pos-val[0][rows, ticks+12]).norm(dim=-1).mean()
        tr = (rot*val[1][rows, ticks+12]).sum((-1, -2))
        deg = torch.rad2deg(torch.acos(((tr-1)*.5).clamp(-1., 1.))).mean()
        spin = (mv(transform(rot, shape[-1]), momentum)-val[3][rows, ticks+12]).norm(dim=-1).mean()
        actual = np.array([mm.item(), deg.item(), spin.item()])
        expected = np.array([best[k] for k in METRICS])
        print(name, best['step'], actual, 'CPU difference', actual-expected, flush=True)
        # FP32 contact feature selection and line-search ties can differ on CPU and CUDA.
        np.testing.assert_allclose(actual, expected, atol=.01, rtol=0., err_msg=name)
