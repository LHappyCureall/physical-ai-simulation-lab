"""V171. Fit on V152, V156 and V160, calibrate on V164 and evaluate on V168."""
from argparse import ArgumentParser

import numpy as np

from carry_lab.spin_fit import collect, history
from descent_lab import spin_timing
from evidence_lab.spin_fit import targets, INPUTS, distance
from evidence_lab.spin_refresh import adaptive as fixed_restart, detection
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from refine_lab.score_metrics import indices
from . import spin

REQUEST_RATE = .225
TRAIN = history.DIR.parent
TUNE = spin.prior.prior.DIR.parent
CHECK = spin.prior.DIR.parent


def prepare(data, parent):
    """Only the residual and severe-event labels read simulator truth."""
    s = spin.signals(parent, *(data[k] for k in INPUTS))
    o = spin.observe(*(data[k] for k in spin.PAST), data['props'])
    p = spin.prior.predict(parent, s, o)
    x, urgency, peak = spin.features(s, o, p)
    actual = data['actual'][:, :, 0, 3:]
    residual = np.degrees(spin.wrap(spin.yaw(actual)-spin.yaw(p['quaternion'])))
    return dict(x=x, residual=residual, valid=data['h'][:, None] > np.arange(4),
                event=targets(s, p['parent']['parent'], actual), actual=actual,
                score=p['refresh_score'], q=p['quaternion'], urgency=urgency, peak=peak,
                v159=p['parent']['parent']['quaternion'], v163=p['parent']['quaternion'])


def panel(root, parent):
    key, expected = {TRAIN: ('v159', spin.prior.prior.PARENT),
                     TUNE: ('v163', spin.prior.PARENT), CHECK: ('q', spin.PARENT)}[root]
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


def weights(valid, labels):
    """Give each layout equal weight within horizon, including repeated prefixes."""
    if {k.split('/')[0] for k in labels} != {'belief', 'steady', 'choice'}:
        raise ValueError('Unexpected source or development overlap')
    key, ids = np.unique(labels, return_inverse=True)
    count = np.zeros((len(key), 4), dtype=int)
    np.add.at(count, ids, valid)
    i, j = np.nonzero(valid)
    return 1./count[ids[i], j]


def fit(data, labels, penalty):
    m = data['valid']
    vote = weights(m, labels)
    x, y = data['x'][m], data['residual'][m]
    scale = np.sqrt(np.average(x**2, axis=0, weights=vote)).clip(.01)
    x = (x/scale).clip(-5., 5.)
    x = np.column_stack((x, x*data['peak'][m][:, None]))
    b = np.zeros(x.shape[1])
    for _ in range(20):
        # Six-degree Huber transition reduces the influence of ambiguous flips.
        w = vote*6./np.maximum(6., abs(x@b-y))
        h = (x.T*w)@x+penalty*np.eye(len(b))
        b = np.linalg.solve(h, x.T@(w*y))
    normal, rare = np.split(b, 2)
    return dict(regular=normal, rare=rare, scale=scale, gain=np.ones(4))


def delta(net, d):
    return spin.correction(net, d['x'], d['peak'])


def evaluate(d, shift):
    return distance(spin.rotate(d['q'], np.radians(shift)), d['actual'])


def calibrate(data, labels, d):
    """Choose angular shrinkage and a severity-sensitive camera budget on V164."""
    trials, nets = [], []
    gains = np.linspace(0., 2., 9)
    for penalty in (10., 50., 250.):
        net = fit(data, labels, penalty)
        losses = []
        for gain in gains:
            error = evaluate(d, delta(dict(net, gain=np.full(4, gain)), d))
            loss = error+.25*(error-spin.TAIL).clip(0.)
            losses.append([float(np.mean(loss[m, j])) for j, m in enumerate(d['valid'].T)])
        # Favor a common gain. Shrink the per-horizon objective halfway to the
        # pooled value to avoid fitting one or two rare, four-push outliers.
        pooled = np.average(losses, axis=1, weights=[1, 1, 1, 2])
        combined = .5*np.array(losses)+.5*pooled[:, None]
        net['gain'] = gains[combined.argmin(0)]
        # Real-time contact ranking consumes horizon one, so select that gain
        # solely on its own loss. Long-horizon accuracy cannot override it.
        net['gain'][0] = gains[np.argmin(np.array(losses)[:, 0])]
        trials.append(dict(penalty=penalty, gain=net['gain'].tolist(), losses=losses,
                           objective=float(combined.min(0).mean())))
        nets.append(net)
    best = int(np.argmin([v['objective'] for v in trials]))
    net = nets[best]
    # Fixed urgency slope. Only the location is calibrated to the request budget.
    net.update(center=float(d['urgency'][:, 0].mean()), slope=.4)
    cutoff = d['score'][:, 0]+net['slope']*(d['urgency'][:, 0]-net['center'])
    net['threshold'] = float(np.quantile(cutoff, 1.-REQUEST_RATE))
    return net, dict(gains=gains.tolist(), trials=trials, best=best, threshold=net['threshold'],
                     center=net['center'], slope=net['slope'], request_rate=REQUEST_RATE)


def adaptive(cases, draws, ids, errors, scores, thresholds):
    """Match the first dynamic crossing exactly and retain raw event probabilities."""
    if not len(ids):
        return dict(layouts=0, rows=[])
    if (thresholds.shape != scores.shape or not np.isfinite(thresholds).all()
            or np.any((thresholds <= 0.) | (thresholds >= 1.))):
        raise ValueError('Invalid thresholds')
    if not np.isfinite(scores).all() or np.any((scores < 0.) | (scores > 1.)):
        raise ValueError('Invalid event probabilities')
    out = fixed_restart(cases, draws, ids, errors, (scores >= thresholds).astype(float), .5)
    out.pop('threshold')
    for i, row in enumerate(out['rows']):
        row.update(scores=scores[i].tolist(), thresholds=thresholds[i].tolist())
    return out


def report(net, root, d, src, cases, prior_threshold):
    threshold = spin.trigger(net, d['urgency'])
    predicted = evaluate(d, delta(net, d))
    baseline = distance(d['q'], d['actual'])
    ordinary = evaluate(d, delta(dict(net, rare=np.zeros(spin.WIDTH)), d))

    def stats(x):
        return dict(mean_deg=float(x.mean()), below_ten=int((x<10.).sum()), severe=int((x>spin.TAIL).sum()))
    summary = [dict(v167=stats(baseline[m,k]), v171=stats(predicted[m,k]),
                    no_extreme=stats(ordinary[m,k]),
                    fixed=detection(d['event'][m,k], d['score'][m,k], prior_threshold),
                    event=detection(d['event'][m,k], d['score'][m,k], threshold[m,k]))
               for k,m in enumerate(d['valid'].T)]
    complete = np.flatnonzero(src['h'] == 4)
    ids = src['index'][complete]
    suffix = complete[:, None]+np.arange(4)
    if (np.any(src['index'][suffix] != ids[:,None]) or np.any(src['h'][suffix] != np.arange(4,0,-1))):
        raise ValueError('Missing forecast suffix')
    endpoints = predicted[suffix, np.arange(3, -1, -1)]
    return dict(rollout=digest(root/'rollout.json'), receipts=digest(root/'uncertainty.json'), scores=summary,
                adaptive=adaptive(cases, indices(cases), ids, endpoints, d['score'][complete,:3],
                                  threshold[complete,:3]))


def merge(a, b):
    return {k:np.concatenate([a[k], b[k]]) for k in a}


def train(check=True):
    parent = spin.prior.load()
    src = collect()
    new, samples, _ = panel(TRAIN, parent)
    d = merge(prepare(src, parent), new)
    labels = list(src['key'])+['choice/'+str(i) for i in samples['index']]
    tune = panel(TUNE, parent)
    net, calibration = calibrate(d, labels, tune[0])
    result = dict(parent=digest(spin.PARENT), archive=digest(history.DIR/'calibration.npz'),
                  training=digest(TRAIN/'rollout.json'), receipts=digest(TRAIN/'uncertainty.json'),
                  layouts=len(set(labels)), windows=d['valid'].sum(0).tolist(),
                  events=(d['valid'] & d['event']).sum(0).tolist(), calibration=calibration,
                  development=report(net, TUNE, *tune, parent['threshold']))
    print('Calibration', calibration['best'], net['gain'], net['threshold'], flush=True)
    print('V164', result['development']['scores'][-1], flush=True)
    if check:
        result['historical'] = report(net, CHECK, *panel(CHECK, parent), parent['threshold'])
        print('V168', result['historical']['scores'][-1], flush=True)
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
        compare(dict(**result, weights=digest(path)), read(meta), 'V171 rotation')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--dry', action='store_true')
    main(**vars(cli.parse_args()))
