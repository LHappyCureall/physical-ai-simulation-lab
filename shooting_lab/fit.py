"""Fit the short-horizon planar accelerator on older captures, then calibrate on V30."""
import argparse
from pathlib import Path
import math

import numpy as np
import torch

from object_lab.observations import digest
from object_lab.model import CENTER, WIDTH
from object_lab.protocol import make
from object_lab.score import save
from pose_lab.audit import read
from unified_lab.shapes import catalog, offsets
from .robot import arm_layout
from .surrogate import Stroke, network, planar, pack_layout, radius_features

REF = Path(__file__).resolve().parents[1]/'reference'


def simulated(key):
    spec = make(key)
    with np.load(REF/'objects/training'/f'{key}.npz') as f:
        np.testing.assert_array_equal(f['ids'], spec['ids'])
        x, y = f['x'][:, [0, -1]].transpose(1, 0, 2, 3)
        np.testing.assert_allclose(f['y'][:, 0], (spec['props'][:, 0]-CENTER)/WIDTH, atol=1.e-5)
        def decode(a):
            return np.concatenate((a[..., :2]*.22, np.arctan2(a[..., 6:7], a[..., 3:4])), -1)
        cells = [offsets(t) for t in catalog()]
        packed = np.stack([pack_layout([c, c, c])[0] for c in cells])[spec['ids']]
        return decode(x), spec['cmd'], packed, f['y'][:, 0], decode(y)


def executed(version):
    """V28 actual pushes for fitting, disjoint V30 decisions for interval calibration."""
    examples, fingerprints = [], {}
    for split in ('low', 'high'):
        root = REF/version/'robot'/split
        layout = pack_layout(arm_layout(split))
        for path in sorted(root.glob('*-???.json')):
            for obj in (path, path.with_suffix('.npz')):
                fingerprints[obj.relative_to(REF).as_posix()] = digest(obj)
            record = read(path)
            prop = record['properties']
            known = (np.array([prop['masses_kg'][0], prop['friction'][0]])-CENTER)/WIDTH
            with np.load(path.with_suffix('.npz')) as f:
                obs, u = f['observed'], f['actions']
                truth = f['state'][f['ticks'], :, :7]
            for k, action in enumerate(u):
                if version == 'adjoint':
                    if k == 0:
                        continue
                    z = np.asarray(record['plans'][k]['coupled']['points'])
                else:
                    z = known
                examples.append((planar(obs[k]), action, layout, z, planar(truth[k+1])))
    return tuple(map(np.stack, zip(*examples))), fingerprints


def quantile(scores):
    if len(scores) < 10 or not np.isfinite(scores).all():
        raise ValueError('Invalid calibration scores')
    return float(np.sort(scores)[math.ceil(.90*(len(scores)+1))-1])


def tensors(data):
    return tuple(torch.as_tensor(x, dtype=torch.float32) for x in data)


@torch.no_grad()
def predicted(net, data):
    s, u, cells, z, y = tensors(data)
    repeat = lambda x: x.repeat_interleave(z.shape[1], dim=0)
    return net(repeat(s), repeat(u), repeat(cells), z.flatten(0, 1)).reshape(len(s), -1, 3, 3).numpy()


def calibration(net, data):
    first = predicted(net, data)
    scale = radius_features(first, data[0])
    errors = np.linalg.norm(first[:, 0, 0, :2]-data[-1][:, 0, :2], axis=-1)*1000.
    return dict(q90=quantile(errors/scale), constant_mm=quantile(errors),
                count=len(scale), errors_mm=errors.tolist(), raw_mm=scale.tolist())


def val(net, data):
    with torch.no_grad():
        p = net(*data[:4])
        diff = p-data[4]
        mm = diff[..., :2].norm(dim=-1).mean(0)*1000.
        angle = torch.rad2deg(torch.atan2(diff[..., 2].sin(), diff[..., 2].cos()).abs()).mean(0)
        score = mm.sum()+.1*angle.sum()
        return dict(score=float(score), position_mm=mm.tolist(), yaw_deg=angle.tolist())


def train(out, steps=2400, adapt=True):
    torch.manual_seed(3200)
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    prior, hashes = executed('coupled')
    sim = tensors(simulated('armtrain'))
    valid = tensors(simulated('armval'))
    real = tensors(prior)
    net = Stroke()
    optim = torch.optim.AdamW(net.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=.00015)
    trace = []
    for k in range(1, steps+1):
        i = torch.randint(len(sim[0]), (128,))
        j = torch.randint(len(real[0]), (24,))
        s, u, cells, z, y = (torch.cat((x[i], r[j])) if adapt else x[i] for x, r in zip(sim, real))
        pred = net(s, u, cells, z)
        err = pred-y
        xy = (err[..., :2].square().sum(-1)+.002**2).sqrt()
        per_body = xy+.012*(1.-err[..., 2].cos())
        loss = per_body.sum(-1).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optim.step()
        schedule.step()
        if k % 200 == 0 or k == steps:
            info = val(net, valid)
            if not trace or info['score'] < min(r['score'] for r in trace):
                best = {n: t.detach().numpy().copy() for n, t in net.state_dict().items()}
            trace.append(dict(step=k, **info))
            print(k, round(info['score'], 3), flush=True)
    data, cal_hashes = executed('adjoint')
    cal = calibration(network(best), data)
    np.savez(out/'weights.npz', **best, _q90=cal['q90'], _constant_mm=cal['constant_mm'])
    src = {f'objects/training/{k}.npz': digest(REF/f'objects/training/{k}.npz')
           for k in ('armtrain', 'armval')}
    save(out/'train.json', dict(seed=3200, steps=steps, simulated=len(sim[0]), validation=len(valid[0]),
        executed=len(real[0]) if adapt else 0, history=trace, selected=min(trace, key=lambda r:r['score'])['step'],
        calibration=cal, sources={**src, **(hashes if adapt else {}), **cal_hashes}))


def audit(path):
    torch.set_num_threads(1)
    meta = read(path/'train.json')
    for name, expected in meta['sources'].items():
        if digest(REF/name) != expected:
            raise ValueError('Changed accelerator source '+name)
    with np.load(path/'weights.npz') as src:
        net = network(src)
        best = min(meta['history'], key=lambda r:r['score'])
        assert best['step'] == meta['selected'] and meta['history'][-1]['step'] == 2400
        np.testing.assert_allclose(val(net, tensors(simulated('armval')))['score'], best['score'], atol=1.e-5)
        holdout, _ = executed('adjoint')
        cal = calibration(net, holdout)
        for name, x in cal.items():
            np.testing.assert_allclose(x, meta['calibration'][name], atol=1.e-4)
        for key in ('q90', 'constant_mm'):
            np.testing.assert_allclose(src['_'+key], cal[key], atol=1.e-5)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    cli.add_argument('--sim-only', action='store_true')
    args = cli.parse_args()
    train(args.out, adapt=not args.sim_only)
