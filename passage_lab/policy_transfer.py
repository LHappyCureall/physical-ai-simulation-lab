"""Frozen forecasts on executed V38 actions in V46, before choosing a new action."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import HZ
from pose_lab.audit import compare, read
from refine_lab.learn_transfer import episode
from unified_lab.arm_score import _scan
from . import policy as net, policy_fit as fit
from .policy_data import STUDIES
from .robot import BUDGET, protocol


def frozen(folder):
    """Refit the two controls solely on their original replay partitions."""
    with np.load(folder/'samples.npz', allow_pickle=False) as archive:
        data = dict(archive)
    pair = fit.pairs(data)
    x, y, part = (data[k] for k in ('x','y','part'))
    models = {'paired':net.load(folder/'weights.npz')}
    for name, width in (('distance',len(net.BASIC)), ('pointwise',net.WIDTH)):
        models[name] = fit.fit(x,y,part,pair,width,0.)[0]
    return models


def observed(src, case, split, scan, reset, goal):
    """Verify V38 camera poses and exclude strokes after the first observed violation."""
    actions = episode(src, case, split, scan, reset, goal)
    with np.load(src/f'v38-{case:03d}.npz', allow_pickle=False) as z:
        state, t = z['state'].astype(float), z['ticks']
    drift = np.linalg.norm(state[:, 1:, :2]-state[:1, 1:, :2], axis=-1).max(1)
    peak = np.maximum.accumulate(drift)
    axis = goal-state[0, 0, :2]
    axis /= np.linalg.norm(axis)
    diff = goal-state[-1, 0, :2]
    outcome = np.array([peak[-1] <= .020 and np.linalg.norm(diff) <= .010, diff@axis > .010],float)
    rows = []
    for a in actions:
        k = a['stroke']
        if peak[t[k]] <= .020:
            f = net.features(a['start'],a['origin'],goal,a['command'][None],
                             a['prediction'][None],scan[2],BUDGET-k)[0]
            rows.append((k,f,outcome))
    return rows, len(actions)-len(rows)


def key(layout):
    s, goal, _ = layout
    return tuple(np.round(np.r_[s[:, :2].ravel(), goal],7))


def fresh(root, hashes):
    seen = {key(layout) for _, make, blocks in STUDIES for block in blocks
            for s in ('low','high') for layout in make(block)[2](s)}
    modes, splits, make = protocol('paired')
    rows, cases = [], []
    for split in ('low','high'):
        src = root/'paired'/split
        meta = read(src/'manifest.json')
        layouts = make(split)
        expected = sorted(f'{m}-{i:03d}' for m in modes for i in range(len(layouts)))
        if (meta['block'] != 'paired' or meta['split'] != split or meta['seed'] != splits[split][0]
                or sorted(meta['recordings']) != expected or meta['hz'] != HZ
                or meta['stroke_budget'] != BUDGET or meta['model_sha256'] != hashes['learning/weights.npz']):
            raise ValueError('Wrong cohort or checkpoint')
        scan = _scan(src/'scan.npz',meta['scan_sha256'])
        for path in [src/'manifest.json',src/'scan.npz',*sorted(src.glob('v38-*.*'))]:
            hashes[path.relative_to(root).as_posix()] = digest(path)
        for i, layout in enumerate(layouts):
            code = key(layout)
            if code in seen:
                raise ValueError('Repeated or training layout')
            seen.add(code)
            eligible, ignored = observed(src,i,split,scan,*layout[:2])
            rows.extend((len(cases),k,f,y) for k,f,y in eligible)
            cases.append(dict(case=i,split=split,eligible=len(eligible),after_breach=ignored))
    return tuple(np.stack(items) for items in zip(*rows)), cases


def summarize(data, models):
    groups, stroke, features, labels = data
    unique, gid = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(fit.SEED).integers(len(unique),size=(5000,len(unique)))
    probs = {key:net.probabilities(model,features) for key,model in models.items()}
    result = dict(layouts=len(unique),actions=len(features),bootstrap=5000,seed=fit.SEED)
    for h,label in enumerate(fit.HEADS):
        y = labels[:,h]
        scores = {key:fit.metrics(y, p[:,h]) for key,p in probs.items()}
        for base in ('distance','pointwise'):
            gain = (probs[base][:,h]-y)**2-(probs['paired'][:,h]-y)**2
            resample = np.bincount(gid,weights=gain)[draws].sum(1)/np.bincount(gid)[draws].sum(1)
            scores[base+'_vs_paired'] = dict(reduction=float(gain.mean()),
                                             ci95=np.percentile(resample,[2.5,97.5]).tolist())
        first = stroke == 1
        scores['first_after_probe'] = {k:fit.metrics(y[first], p[first,h]) for k,p in probs.items()}
        result[label] = scores
    return result


def audit(root, publish=False):
    folder = root/'learning'
    dest = folder/'transfer.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    hashes = {f'learning/{name}.npz':digest(folder/(name+'.npz')) for name in ('weights','samples')}
    models = frozen(folder)
    data, cases = fresh(root,hashes)
    summary = summarize(data,models)
    result = dict(summary=summary, cases=cases, sources=hashes)
    if publish:
        save(dest,result)
    else:
        compare(result,read(dest),'V45 frozen transfer')
    return summary


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    opts = cli.parse_args()
    print(audit(opts.root,opts.publish))
