"""Fit logged-policy continuation probabilities with disjoint physical resets."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from horizon_lab.robot import protocol as v40
from refine_lab.robot import protocol as v42
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from unified_lab.arm_score import _scan
from . import viability as net


ROOT = net.DEFAULT.parents[2]
PARTS = ('train', 'validation', 'test')
PENALTY = (1., 4., 16., 64.)
SEED = 43084


def partition(block, study, case):
    if study == 'horizon':
        if block == 'reserve':
            return 2
        return int(block == 'holdout' and case >= 40)
    return int(case >= 34)+int(case >= 42)


def collect(root=ROOT):
    rows, records, sources, seen = [], [], {}, set()
    for study, protocol, blocks in [('horizon', v40, ('paired','holdout','reserve')),
                                    ('refine', v42, ('paired',))]:
        for block in blocks:
            modes, _, schedule = protocol(block)
            for split in ('low','high'):
                src = root/study/block/split
                scan = src/'scan.npz'
                sources[scan.relative_to(root).as_posix()] = digest(scan)
                layout = _scan(scan, read(src/'manifest.json')['scan_sha256'])[2]
                for i, (initial, goal, _) in enumerate(schedule(split)):
                    key = tuple(np.round(np.r_[initial[:, :2].ravel(), goal], 7))
                    if key in seen:
                        raise ValueError('Repeated layout')
                    group = len(seen)
                    seen.add(key)
                    part = partition(block, study, i)
                    for mode in modes:
                        path = src/f'{mode}-{i:03d}.npz'
                        name = path.relative_to(root).as_posix()
                        sources[name] = digest(path)
                        with np.load(path, allow_pickle=False) as z:
                            np.testing.assert_allclose(z['initial'], initial, atol=1.e-7, rtol=0.)
                            np.testing.assert_allclose(z['goal'], goal, atol=1.e-7, rtol=0.)
                            state, t, poses = z['state'].astype(float), z['ticks'], z['observed']
                        drift = np.linalg.norm(state[:, 1:, :2]-state[:1, 1:, :2], axis=-1).max(1)
                        peak = np.maximum.accumulate(drift)
                        ok = peak[-1] <= .020 and np.linalg.norm(state[-1, 0, :2]-goal) <= .010
                        index = len(records)
                        ids = np.arange(1, min(5, len(t)))
                        ids = ids[(peak[t[ids]] <= .020) & np.isfinite(poses[ids]).all((1, 2))]
                        if len(ids):
                            x = net.features(poses[ids], poses[0], goal, layout, 5-ids)
                            for k, f in zip(ids, x):
                                # Omit already successful or failed states at inference thresholds.
                                if f[0] > .010 and f[1] <= .020:
                                    rows.append((part, group, index, k, int(ok), *f))
                        records.append(dict(name=name, partition=PARTS[part], group=group, success=bool(ok)))
    data = np.array(rows)
    return dict(part=data[:, 0].astype(int), group=data[:, 1].astype(int),
                episode=data[:, 2].astype(int), stroke=data[:, 3].astype(int),
                y=data[:, 4], x=data[:, 5:]), dict(sources=sources, episodes=records)


def fit(x, y, width, penalty):
    mean = x.mean(0)
    std = x.std(0).clip(1.e-6)
    f = ((x[:, :width]-mean[:width])/std[:width]).clip(-4., 4.)
    def loss(theta):
        w, b = theta[:width], theta[-1]
        logits = f@w+b
        err = expit(logits)-y
        return (np.sum(np.logaddexp(0., logits)-logits*y)+.5*penalty*(w@w),
                np.r_[f.T@err+penalty*w, err.sum()])
    result = minimize(loss, np.zeros(width+1), method='L-BFGS-B', jac=True,
                      options=dict(ftol=1.e-13, maxiter=500))
    if not result.success:
        raise ArithmeticError(result.message)
    return dict(w=np.pad(result.x[:-1], (0, net.WIDTH-width)), b=np.asarray(result.x[-1]),
                mean=mean, std=std)


def metrics(y, p):
    pos = y.sum()
    auc = ((rankdata(p)@y-pos*(pos+1.)*.5)/(pos*(len(y)-pos))) if 0 < pos < len(y) else None
    return dict(n=len(p), rate=float(y.mean()), mean_prob=float(p.mean()),
                brier=float(np.mean((p-y)**2)), auc=None if auc is None else float(auc))


def train(data):
    masks = [data['part'] == k for k in range(3)]
    x, y = data['x'], data['y']
    models, sweep = {}, {}
    for key, width in (('basic', len(net.BASIC)), ('geometry', net.WIDTH)):
        trials = [fit(x[masks[0]], y[masks[0]], width, lam) for lam in PENALTY]
        losses = [metrics(y[masks[1]], net.estimate(m, x[masks[1]]))['brier'] for m in trials]
        selected = int(np.argmin(losses))
        models[key] = trials[selected]
        sweep[key] = dict(validation_brier=losses, selected_penalty=PENALTY[selected])
    winner = min(models, key=lambda k: min(sweep[k]['validation_brier']))
    result = dict(features=net.NAMES, penalty=PENALTY, sweep=sweep, deployed=winner)
    for part, mask in zip(PARTS, masks):
        groups, gid = np.unique(data['group'][mask], return_inverse=True)
        probs = {k: net.estimate(m, x[mask]) for k, m in models.items()}
        target = y[mask]
        result[part] = dict(layouts=len(groups), **{k:metrics(target, p) for k, p in probs.items()})
        if part == 'test':
            gain = (target-probs['basic'])**2-(target-probs['geometry'])**2
            sample = np.random.default_rng(SEED).integers(len(groups), size=(5000,len(groups)))
            bootstrap = np.bincount(gid, weights=gain)[sample].sum(1)/np.bincount(gid)[sample].sum(1)
            result['test'].update(gain=float(gain.mean()), ci95=np.percentile(bootstrap,[2.5,97.5]).tolist())
    return models[winner], result


def audit(dst, publish=False):
    files = [dst/f for f in ('weights.npz', 'records.json', 'samples.npz', 'scores.json')]
    if publish and any(p.exists() for p in files):
        raise FileExistsError('New training output required')
    data, index = collect()
    model, scores = train(data)
    if publish:
        save(files[1], index)
        np.savez_compressed(files[2], **data)
        np.savez_compressed(files[0], **model)
        save(files[3], scores)
    else:
        compare(index, read(files[1]), 'replay')
        compare(scores, read(files[3]), 'scores')
        for file, expected in ((files[0], model), (files[2], data)):
            with np.load(file, allow_pickle=False) as z:
                if expected.keys() != set(z.files):
                    raise ValueError('Unexpected data fields')
                for name, values in expected.items():
                    np.testing.assert_allclose(z[name], values, rtol=1.e-5, atol=1.e-7)
    return scores


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('dst', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    print(audit(args.dst, args.publish))
