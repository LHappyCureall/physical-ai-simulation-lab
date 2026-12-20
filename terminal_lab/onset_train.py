"""Fit V54 target-push classifiers using only the locked V51 Franka inventory."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from continual_lab import experience, robot
from continual_lab.score_events import contact_count
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import onset

TRAIN = ('archive', 'v49_low', 'v49_high', 'v50_low', 'v50_high')
HOLDOUT = ('retention', 'validation')
SOURCE = 'a0f11623e3e03a277829a7be79a0724bc082ed42d7286eb9e37b0637f20c77de'
SEEDS = (54011, 54012, 54013)
EPOCHS = (10, 20, 40, 80, 120, 200, 320)
FOLDS = 5


def historical():
    data, inputs = experience.build()
    folder = robot.MODEL.parent
    report = read(folder/'training.json')
    compare(inputs, report['inputs'], 'historical Franka recordings')
    if digest(folder/'examples.npz') != SOURCE or report['examples_sha256'] != SOURCE:
        raise ValueError('Unexpected historical examples')
    with np.load(folder/'examples.npz', allow_pickle=False) as z:
        for k, v in data.items():
            if v.dtype.kind == 'f':
                np.testing.assert_allclose(v, z[k], atol=1.e-7, rtol=1.e-5)
            else:
                np.testing.assert_array_equal(v, z[k])
    if set(data['role']) != set(TRAIN+HOLDOUT):
        raise ValueError('Unexpected historical split')
    # Recount each channel from measured impulses independently of response.events.
    groups = []
    for key in np.unique(data['source']):
        ids = np.flatnonzero(data['source'] == key)
        with np.load(robot.ROOT.parent/(key+'.npz'), allow_pickle=False) as z:
            ticks, contact = z['ticks'], z['contact']
        for i in ids:
            k = data['stroke'][i]
            value = contact_count(contact[ticks[k]:ticks[k+1]])
            if k < 1 or min(value, 2) != data['event'][i]:
                raise ValueError('Incorrect onset target')
        # The active and passive V49 variants share an initial layout.
        group = key.replace('discovery/passive/', 'discovery/')
        groups.extend((int(i), group) for i in ids)
    data['layout'] = np.array([g for _, g in sorted(groups)])
    for g in np.unique(data['layout']):
        if len(set(data['role'][data['layout'] == g])) != 1:
            raise ValueError('A layout crosses replay roles')
    return data


def weights(y, variant):
    counts = np.bincount(y, minlength=3)
    if not counts.min() or variant not in onset.VARIANTS:
        raise ValueError('Require all three classes and a known weighting')
    return np.full(len(y), 1./len(y)) if variant == 'uniform' else 1./(3.*counts[y])


def gradient(net, x, y, weight):
    h, p = onset.forward(net, x)
    delta = p-np.column_stack((y > 0, y == 2))
    delta[:, :, 1] *= y > 0
    delta *= weight[None, :, None]
    dh = (delta@net['v'].transpose(0, 2, 1))*(1.-h*h)
    return dict(w=x.T@dh+.003*net['w'], b=dh.sum(1, keepdims=True),
                v=h.transpose(0, 2, 1)@delta+.003*net['v'], c=delta.sum(1, keepdims=True))


def fits(raw, y, variant, stop):
    x = onset.design(raw)
    center, scale = x.mean(0), x.std(0).clip(.001)
    x = ((x-center)/scale).clip(-4., 4.)
    weight = weights(y, variant)
    rng = [np.random.default_rng(seed) for seed in SEEDS]
    net = {k: np.stack([r.normal(0., .15 if k == 'w' else .05, shape[1:]) for r in rng])
           if k in ('w', 'v') else np.zeros(shape)
           for k, shape in onset.SHAPES.items() if k not in ('mean', 'scale')}
    m, v = ({k: np.zeros_like(a) for k, a in net.items()} for _ in range(2))
    for step in range(1, stop+1):
        gradient_step = gradient(net, x, y, weight)
        for k, g in gradient_step.items():
            m[k] = .9*m[k]+.1*g
            v[k] = .999*v[k]+.001*g*g
            net[k] -= .009*(m[k]/(1.-.9**step))/(np.sqrt(v[k]/(1.-.999**step))+1.e-8)
        if step in EPOCHS:
            yield step, dict(mean=center, scale=scale, **{k: a.copy() for k, a in net.items()})


def ap(y, score):
    order = np.argsort(-score, kind='stable')
    idx = np.flatnonzero(np.r_[np.diff(score[order]) != 0., True])
    positive = y[order].cumsum()[idx]
    return float(np.dot(positive/(idx+1.), np.diff(np.r_[0, positive]))/positive[-1])


def metrics(y, p):
    matrix = np.zeros((3, 3), int)
    np.add.at(matrix, (y, p.argmax(1)), 1)
    recall = matrix.diagonal()/matrix.sum(1)
    has = y > 0
    predicted = 1.-p[:, 0] >= .5
    return dict(strokes=len(y), confusion=matrix.tolist(), recall=recall.tolist(),
                accuracy=float(np.mean(y == p.argmax(1))), balanced_accuracy=float(recall.mean()),
                brier=float(np.square(p-np.eye(3)[y]).sum(1).mean()),
                any_recall=float(predicted[has].mean()), specificity=float((~predicted[~has]).mean()),
                any_ap=ap(has, 1.-p[:, 0]), no_ap=ap(~has, p[:, 0]), single_ap=ap(y == 1, p[:, 1]),
                multiple_ap=ap(y == 2, p[:, 2]))


def crossfit(x, y, layout):
    order = np.random.default_rng(54000).permutation(np.unique(layout))
    split = {name: i % FOLDS for i, name in enumerate(order)}
    fold = np.array([split[g] for g in layout])
    results = []
    all_scores = {}
    for mode in onset.VARIANTS:
        scores = {epoch: np.full((len(x), 3), np.nan) for epoch in EPOCHS}
        for k in range(FOLDS):
            train, val = fold != k, fold == k
            for step, net in fits(x[train], y[train], mode, max(EPOCHS)):
                scores[step][val] = onset.predict(net, x[val])
        for step in EPOCHS:
            np.testing.assert_allclose(scores[step].sum(1), 1.)
        all_scores[mode] = scores
    for step in EPOCHS:
        scores = {mode: metrics(y, paths[step]) for mode, paths in all_scores.items()}
        objective = float(np.mean([v['balanced_accuracy'] for v in scores.values()]))
        results.append(dict(step=step, objective=objective, metrics=scores))
    return max(results, key=lambda r: r['objective'])['step'], results


def train(out, publish=False):
    if publish and out.exists():
        raise FileExistsError(out)
    data = historical()
    x, y = data['x'], data['event']
    train_mask = np.isin(data['role'], TRAIN)
    step, cv = crossfit(x[train_mask], y[train_mask], data['layout'][train_mask])
    result = dict(source=SOURCE, seeds=list(SEEDS), train=list(TRAIN), holdout=list(HOLDOUT),
                  cross_validation=cv, selected=step, splits={}, metrics={})
    masks = dict(fit=train_mask, holdout=~train_mask, **{k: data['role'] == k for k in HOLDOUT})
    for key, ix in masks.items():
        result['splits'][key] = dict(layouts=len(np.unique(data['layout'][ix])),
                                     classes=np.bincount(y[ix], minlength=3).tolist())
    params = {}
    for mode in onset.VARIANTS:
        net = list(fits(x[train_mask], y[train_mask], mode, step))[-1][1]
        params.update({mode+'_'+k: v for k, v in net.items()})
        result['metrics'][mode] = {k: metrics(y[ix], onset.predict(net, x[ix])) for k, ix in masks.items()}
    file = out/'weights.npz'
    if publish:
        out.mkdir(parents=True)
        np.savez_compressed(file, **params)
    result['sha256'] = digest(file)
    saved = onset.load(file)
    for mode, model in saved.items():
        for key, a in model.items():
            np.testing.assert_allclose(a, params[mode+'_'+key], atol=1.e-7, rtol=1.e-5)
    if publish:
        save(out/'training.json', result)
    else:
        compare(result, read(out/'training.json'), 'V54 historical classifier')
    print(result['splits'], 'selected', step)
    for mode in onset.VARIANTS:
        print(mode, result['metrics'][mode]['holdout'])


def fresh_edges(active, begin, end, gap):
    """Count a channel only if it was quiet for the preceding gap, even across strokes."""
    if not 0 < gap <= begin < end <= len(active):
        raise ValueError('Invalid history window')
    prefix = np.vstack((np.zeros(active.shape[1], int), active.cumsum(0)))
    prior = prefix[begin:end]-prefix[begin-gap:end-gap]
    return min(2, int(np.count_nonzero(active[begin:end] & (prior == 0))))


def paired(data, ix, forecasts):
    y = data['event'][ix]
    layout, group = np.unique(data['layout'][ix], return_inverse=True)
    draw = np.random.default_rng(54035).integers(len(layout), size=(10000, len(layout)))
    counts = np.zeros((len(layout), 3), int)
    np.add.at(counts, (group, y), 1)
    correct = []
    for k in onset.VARIANTS:
        matrix = np.zeros_like(counts)
        np.add.at(matrix, (group, y), forecasts[k].argmax(1) == y)
        correct.append(matrix)
    delta = correct[0]-correct[1]
    den = counts[draw].sum(1)
    keep = den.min(1) > 0
    gains = delta[draw].sum(1)[keep]/den[keep]
    samples = np.column_stack((gains, gains.mean(1)))
    return dict(draws=len(draw), valid=int(keep.sum()), layouts=len(layout), seed=54035,
                recall_and_macro_ci95=np.percentile(samples, [2.5, 97.5], axis=0).T.tolist())


def assessment(out, publish=False):
    file = out/'assessment.json'
    if publish and file.exists():
        raise FileExistsError(file)
    report = read(out/'training.json')
    compare(digest(out/'weights.npz'), report['sha256'], 'fixed V54 classifier')
    net = onset.load(out/'weights.npz')
    data = historical()
    held = np.isin(data['role'], HOLDOUT)
    p = {k: onset.predict(v, data['x'][held]) for k, v in net.items()}
    diagnostics = {}
    carry = np.zeros(len(held), bool)
    targets = dict(reset=data['event'], continuous=np.zeros(len(held), int), quiet=np.zeros(len(held), int))
    for key in np.unique(data['source']):
        with np.load(robot.ROOT.parent/(key+'.npz'), allow_pickle=False) as z:
            if float(z['hz']) != 240.:
                raise ValueError('Unexpected Franka rate')
            ticks, active = z['ticks'], z['contact'][:, 0, 1:] > 1.e-7
        for i in np.flatnonzero(data['source'] == key):
            k = data['stroke'][i]
            start, end = ticks[k:k+2]
            carry[i] = np.any(active[start] & active[start-1])
            targets['continuous'][i] = fresh_edges(active, start, end, 1)
            targets['quiet'][i] = fresh_edges(active, start, end, 24)
    for name, y in targets.items():
        scores = {k: metrics(y[held], v) for k, v in p.items()}
        diagnostics[name] = dict(classes=np.bincount(y[held], minlength=3).tolist(), metrics=scores)
        if name == 'reset':
            for k in p:
                compare(scores[k], report['metrics'][k]['holdout'], 'historical scores')
    results = dict(weights=report['sha256'], carry=int(carry.sum()), held_carry=int(carry[held].sum()),
                   diagnostics=diagnostics, balanced_minus_uniform=paired(data, held, p))
    if publish:
        save(file, results)
    else:
        compare(results, read(file), 'V54 contact sensitivity')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=onset.DEFAULT.parent)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--assessment', action='store_true')
    args = parser.parse_args()
    (assessment if args.assessment else train)(args.out, args.publish)
