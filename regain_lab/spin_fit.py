"""V175. Calibrate stage gains on V164/V168 and evaluate once on V172."""
from argparse import ArgumentParser
from itertools import product

import numpy as np

from anchor_lab.spin_timing import comparison
from carry_lab.spin_fit import collect, history
from descent_lab import spin_timing
from evidence_lab.spin_fit import targets, INPUTS, distance
from evidence_lab.spin_refresh import detection
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from pulse_lab.spin_fit import adaptive
from refine_lab.score_metrics import indices
from . import spin


TRAIN = history.DIR.parent
TUNE = (spin.prior.prior.prior.DIR.parent, spin.prior.prior.DIR.parent)
CHECK = spin.prior.DIR.parent


def prepare(src, parent):
    """Form all predictions before constructing labels."""
    s = spin.signals(parent, *(src[k] for k in INPUTS))
    o = spin.observe(*(src[k] for k in spin.PAST), src['props'])
    p = spin.prior.predict(parent, s, o)
    x, attention = spin.features(s, o, p)
    v167 = p['parent']
    v163 = v167['parent']
    v159 = v163['parent']
    actual = src['actual'][:, :, 0, 3:]
    event = targets(s, v159, actual)
    error = spin.wrap(spin.yaw(actual)-spin.yaw(p['quaternion']))
    increment = spin.wrap(np.diff(error, axis=1, prepend=0.))
    severe = (distance(p['quaternion'], actual) > spin.TAIL) | event
    return dict(x=x, attention=attention, error=np.degrees(error), increment=np.degrees(increment),
                valid=src['h'][:, None] > np.arange(4), event=event, severe=severe, actual=actual,
                score=p['refresh_score'], threshold=p['trigger_threshold'], q=p['quaternion'],
                v159=v159['quaternion'], v163=v163['quaternion'], v167=v167['quaternion'])


def panel(root, parent):
    key, expected = {TRAIN: ('v159', spin.prior.prior.prior.PARENT),
                     TUNE[0]: ('v163', spin.prior.prior.PARENT),
                     TUNE[1]: ('v167', spin.prior.PARENT), CHECK: ('q', spin.PARENT)}[root]
    audit = read(root/'rollout.json')
    if audit['weights'] != digest(expected):
        raise ValueError('Unknown historical model')
    cases = audit['paired']['full']['cases']
    if sorted((c['split'], c['case']) for c in cases) != [
            (s, i) for s in ('east', 'high', 'low', 'west') for i in range(27)]:
        raise ValueError('Incomplete historical panel')
    files = read(root/'uncertainty.json')['files']
    for name, value in files.items():
        if digest(root/name) != value:
            raise ValueError('Changed historical file '+name)
    rows, _ = spin_timing.records(root, cases)
    src = {k:np.stack([r[k] for r in rows]) for k in (*INPUTS, *spin.PAST, 'actual', 'h', 'index')}
    data = prepare(src, parent)
    error = distance(data[key], data['actual'])
    issued = [w['rotation_after_deg'] for r in rows for w in r['windows']]
    np.testing.assert_allclose(error[data['valid']], issued, rtol=0., atol=1.e-5)
    return data, src, cases


def merge(batch):
    return {k:np.concatenate([b[k] for b in batch]) for k in batch[0]}


def archive(parent):
    records = collect()
    return prepare(records, parent), list(records['key'])


def weights(valid, labels):
    """Weight each distinct layout once within horizon and balance horizon totals."""
    group = {k.split('/')[0] for k in labels}
    if group != {'choice', 'belief', 'steady'}:
        raise ValueError('Unexpected source or development overlap')
    key, ids = np.unique(labels, return_inverse=True)
    count = np.zeros((len(key), 4), dtype=int)
    np.add.at(count, ids, valid)
    i, j = np.nonzero(valid)
    raw = 1./count[ids[i], j]
    share = np.bincount(j, weights=raw)
    if len(share) != 4 or np.any(share <= 0.):
        raise ValueError('Missing forecast depth')
    return raw*share.mean()/share[j]


def solve(x, y, w, penalty, bound):
    b = np.zeros(x.shape[1])
    for _ in range(20):
        v = w*bound/np.maximum(bound, abs(x@b-y))
        h = (x.T*v)@x+penalty*np.eye(len(b))
        b = np.linalg.solve(h, x.T@(v*y))
    return b


def fit(data, labels, penalty, priority=1.):
    mask = data['valid']
    w = weights(mask, labels)
    x = data['x'][mask]
    scale = np.sqrt(np.average(x**2, axis=0, weights=w)).clip(.01)
    x = (x/scale).clip(-4., 4.)
    y = data['error'][mask]
    tail = data['severe'][mask]
    if not tail.any() or tail.all():
        raise ValueError('Need both routine and extreme contacts')
    # Preserve total mass across priorities, so ridge scales remain comparable.
    focus = w*np.where(tail, priority, 1.)
    focus *= w.sum()/focus.sum()
    endpoint = solve(x, y, focus, penalty, 4.)
    increment = solve(x, data['increment'][mask], focus, penalty, 4.)
    # Dedicated fit with a wider transition for rare high-error contacts.
    rare = solve(x[tail], y[tail], w[tail], penalty, 14.)
    return dict(endpoint=endpoint, increment=increment, rare=rare, scale=scale)


def evaluate(d, shift):
    return distance(spin.rotate(d['q'], np.radians(shift)), d['actual'])



def grid_loss(d, heads, gains, events=True):
    """Compute held-out SO(3) costs for each convex mixture and each depth."""
    losses = []
    for gain in gains:
        error = evaluate(d, heads@gain)
        if not events:
            losses.append([error[m,k].mean() for k, m in enumerate(d['valid'].T)])
            continue
        loss = error+.25*(error-spin.TAIL).clip(0.)
        losses.append([.75*loss[m, k].mean()+.25*loss[m & d['event'][:, k], k].mean()
                       for k, m in enumerate(d['valid'].T)])
    return np.asarray(losses)


def calibrate(data, labels, panels):
    """Select only corrections that survive comparison on two historical panels."""
    gains = np.asarray([g for g in product(np.arange(9)/8., repeat=3) if sum(g) <= 1.])
    trials, nets = [], []
    # Zero is a candidate at every horizon. Shrink towards it whenever the
    # calibration panels disagree. A single outlier can dominate horizon four.
    for penalty, priority in product((25., 125., 625.), (1., 2., 4.)):
        net = fit(data, labels, penalty, priority)
        losses = np.stack([grid_loss(d, spin.paths(net, d['x'], d['attention']), gains)
                            for d in panels])
        change = losses-losses[:, :1, :]
        risk = .5*(change.mean(0)+change.max(0))
        selected = risk.argmin(0)
        net['gain'] = gains[selected]
        results = losses[:, selected, np.arange(4)]
        obj = np.average(risk.min(0), weights=[1., 1., 2., 4.])
        trials.append(dict(penalty=penalty, priority=priority, gain=net['gain'].tolist(), objective=float(obj),
                           baseline=losses[:, 0].tolist(), selected=results.tolist()))
        nets.append(net)
    best = int(np.argmin([trial['objective'] for trial in trials]))
    chosen = nets[best]
    uniform = next(net for net,t in zip(nets, trials, strict=True)
                   if t['penalty'] == trials[best]['penalty'] and t['priority'] == 1.)
    # Strip all event-specific interventions for the paired control, including
    # calibration on extreme errors. Freeze it on the same development layouts.
    plain = gains[gains[:, 2] == 0.]
    losses = np.stack([grid_loss(d, spin.paths(uniform, d['x'], d['attention']), plain, events=False)
                       for d in panels])
    change = losses-losses[:, :1, :]
    risk = .5*(change.mean(0)+change.max(0))
    control = plain[risk.argmin(0)]
    chosen.update(uniform_endpoint=uniform['endpoint'], uniform_increment=uniform['increment'],
                  uniform_gain=control)
    return chosen, dict(trials=trials, best=best, mixtures=len(gains), uniform_gain=control.tolist())


def ablations(net, d):
    heads = spin.paths(net, d['x'], d['attention'])*net['gain']
    combined = heads.sum(-1)
    out = dict(v171=distance(d['q'], d['actual']), v175=evaluate(d, combined))
    for k, name in enumerate(('no_endpoint', 'no_increments', 'no_specialist')):
        out[name] = evaluate(d, combined-heads[..., k])
    out['no_extreme'] = evaluate(d, spin.correction(spin.uniform(net), d['x'], d['attention']))
    return out


def report(net, root, d, src, cases):
    scores = ablations(net, d)
    draws = indices(cases)
    summaries = []
    for k, valid in enumerate(d['valid'].T):
        def stats(values):
            x = values[valid, k]
            return dict(mean_deg=float(x.mean()), p95_deg=float(np.percentile(x, 95)),
                        below_ten=int((x<10.).sum()), severe=int((x>spin.TAIL).sum()))

        def paired(mask):
            use = valid & mask
            change = comparison(src['index'][use], scores['v171'][use,k], scores['v175'][use,k], draws)
            return dict(windows=int(use.sum()), angle=change)

        summaries.append(dict(windows=int(valid.sum()), **{n:stats(v) for n,v in scores.items()},
                              all=paired(True), event=paired(d['event'][:, k]),
                              routine=paired(~d['event'][:, k]),
                              trigger=detection(d['event'][valid,k], d['score'][valid,k], d['threshold'][valid,k])))
    complete = np.flatnonzero(src['h'] == 4)
    ids = src['index'][complete]
    suffix = complete[:, None]+np.arange(4)
    if (np.any(src['index'][suffix] != ids[:,None]) or np.any(src['h'][suffix] != np.arange(4,0,-1))):
        raise ValueError('Missing forecast suffix')
    endpoints = scores['v175'][suffix, np.arange(3, -1, -1)]
    return dict(rollout=digest(root/'rollout.json'), receipts=digest(root/'uncertainty.json'), scores=summaries,
                adaptive=adaptive(cases, draws, ids, endpoints, d['score'][complete,:3],
                                  d['threshold'][complete,:3]))


def train(check=True):
    parent = spin.prior.load()
    old, labels = archive(parent)
    recent, src, _ = panel(TRAIN, parent)
    data = merge((old, recent))
    labels.extend('choice/'+str(i) for i in src['index'])
    panels = [panel(root, parent) for root in TUNE]
    net, calibration = calibrate(data, labels, [d[0] for d in panels])
    result = dict(parent=digest(spin.PARENT), older_archive=digest(history.prior.DIR/'calibration.npz'),
                  archive=digest(history.DIR/'calibration.npz'),
                  training=digest(TRAIN/'rollout.json'), receipts=digest(TRAIN/'uncertainty.json'),
                  sources=sorted({name.split('/')[0] for name in labels}),
                  layouts=len(set(labels)), windows=data['valid'].sum(0).tolist(),
                  events=(data['valid'] & data['event']).sum(0).tolist(),
                  specialist=(data['valid'] & data['severe']).sum(0).tolist(), calibration=calibration,
                  development={root.name:report(net, root, *p) for root,p in zip(TUNE, panels, strict=True)})
    print('Calibration', calibration['trials'][calibration['best']], flush=True)
    for name, item in result['development'].items():
        print(name, [r['all'] for r in item['scores']], flush=True)
    if check:
        result['historical'] = report(net, CHECK, *panel(CHECK, parent))
        print('V172', [r['all'] for r in result['historical']['scores']], flush=True)
    return net, result


def main(publish=False, dry=False):
    path, meta = spin.DIR/'weights.npz', spin.DIR/'fit.json'
    if publish and (dry or path.exists() or meta.exists()):
        raise FileExistsError(path)
    net, result = train(check=not dry)
    if publish:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **net, parent=result['parent'])
        save(meta, dict(**result, weights=digest(path)))
    elif not dry:
        saved = spin.load(path)
        for k,v in net.items():
            np.testing.assert_allclose(v, saved[k], atol=1.e-7, rtol=0.)
        compare(dict(**result, weights=digest(path)), read(meta), 'V175 rotation')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--dry', action='store_true')
    main(**vars(cli.parse_args()))
