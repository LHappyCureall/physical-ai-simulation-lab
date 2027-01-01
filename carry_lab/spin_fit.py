"""V167. Build a contact memory, calibrate on V160, then unlock V164."""
from argparse import ArgumentParser

import numpy as np

from choice_lab import spin_windows as history
from descent_lab import spin_timing
from evidence_lab.spin_fit import targets, INPUTS, distance
from evidence_lab.spin_refresh import adaptive, detection
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from refine_lab.score_metrics import indices
from . import spin

REQUEST_RATE = .20
SOURCES = ('belief', 'steady')
TUNE = history.DIR.parent
CHECK = spin.prior.DIR.parent


def prepare(data, parent):
    """Only labels read simulation truth. Memory keys depend on the V163 predictor."""
    s = spin.signals(parent, *(data[k] for k in INPUTS))
    o = spin.observe(*(data[k] for k in spin.PAST), data['props'])
    p = spin.prior.predict(parent, s, o)
    x = spin.key(s, o, p)
    actual = data['actual'][:, :, 0, 3:]
    residual = np.degrees(spin.wrap(spin.yaw(actual)-spin.yaw(p['quaternion'])))
    return dict(x=x, residual=residual, valid=data['h'][:, None] > np.arange(4),
                event=targets(s, p['parent'], actual), actual=actual, score=p['refresh_score'],
                q=p['quaternion'], previous=p['parent']['quaternion'])


def collect():
    """Use both controllers from V152 and V156. Keep entire layouts on the same side."""
    raw = history.join(history.checked(history.DIR))
    group = np.array([name.split('/')[0] for name in raw['key']])
    if np.isin(group, ('choice', 'evidence', 'carry')).any():
        raise ValueError('Calibration or evaluation source in the memory archive')
    selected = np.isin(group, SOURCES)
    return {k:v[selected] for k,v in raw.items()}


def store(d, labels):
    mask = d['valid']
    x = d['x'][mask]
    center = x.mean(0)
    center[:spin.ODD] = 0.
    scale = np.sqrt(((x-center)**2).mean(0)).clip(.025)
    bank = ((x-center)/scale).clip(-4., 4.)
    key, ids = np.unique(labels, return_inverse=True)
    if set(name.split('/')[0] for name in key) != set(SOURCES):
        raise ValueError('Unexpected memory layout')
    # Both arms can share their first physical probe. Weight the complete
    # layout equally within each horizon to avoid voting twice by accident.
    depth = np.nonzero(mask)[1]
    count = np.zeros((len(key),4), dtype=int)
    np.add.at(count, ids, mask)
    weights = 1./count[ids[np.nonzero(mask)[0]], depth]
    return dict(bank=bank, norm=(bank**2).sum(-1), center=center, scale=scale, weight=weights,
                residual=d['residual'][mask].clip(-spin.CLIP, spin.CLIP), event=d['event'][mask].astype(float))


def panel(root, parent):
    audit = read(root/'rollout.json')
    expected = spin.prior.PARENT if root == TUNE else spin.PARENT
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
    error = distance(data['previous' if root == TUNE else 'q'], data['actual'])
    issued = [w['rotation_after_deg'] for r in rows for w in r['windows']]
    np.testing.assert_allclose(error[data['valid']], issued, rtol=0., atol=1.e-5)
    return data, src, cases


def evaluate(d, delta):
    return distance(spin.rotate(d['q'], np.radians(delta)), d['actual'])


def losses(d, shift):
    error = evaluate(d, shift)
    excess = (error-spin.TAIL).clip(0.)
    return np.array([np.mean((error+.25*excess)[mask, j]) for j,mask in enumerate(d['valid'].T)])


def calibrate(net, d):
    """Weight each horizon equally, then give four-step accuracy a second vote."""
    trials = []
    for width in (.8, 1.2, 1.8, 2.4):
        result = spin.retrieve(dict(net, bandwidth=width), d['x'])
        for regular in (0., 1., 2., 3.):
            for rare in (0., 1., 2., 3.):
                _, shift = spin.update(dict(regular=regular, rare=rare, mix=0.), result, d['score'])
                loss = losses(d, shift)
                trials.append(dict(bandwidth=width, regular=regular, rare=rare,
                                   objective=float(np.average(loss, weights=[1, 1, 1, 2])),
                                   losses=loss.tolist()))
    best = min(trials, key=lambda r:r['objective'])
    net.update({k:best[k] for k in ('regular','rare','bandwidth')})
    result = spin.retrieve(net, d['x'])
    brier = []
    for mix in np.linspace(0., 1., 9):
        risk, _ = spin.update(dict(net, mix=mix), result, d['score'])
        brier.append(float(np.mean((risk[:,0]-d['event'][:,0])**2)))
    net['mix'] = np.argmin(brier)/8.
    risk, _ = spin.update(net, result, d['score'])
    net['threshold'] = float(np.quantile(risk[:,0], 1.-REQUEST_RATE))
    return dict(trials=trials, best=best, brier=brier, mix=net['mix'], threshold=net['threshold'],
                request_rate=REQUEST_RATE)


def report(net, root, d, src, cases):
    memory = spin.retrieve(net, d['x'])
    score, shift = spin.update(net, memory, d['score'])
    _, ordinary = spin.update(dict(net, rare=0.), memory, d['score'])
    predicted = evaluate(d, shift)
    baseline = distance(d['q'], d['actual'])
    ablated = evaluate(d, ordinary)
    def stats(x):
        return dict(mean_deg=float(x.mean()), below_ten=int((x<10.).sum()), severe=int((x>spin.TAIL).sum()))
    summary = [dict(v163=stats(baseline[m,k]), v167=stats(predicted[m,k]),
                    no_extreme=stats(ablated[m,k]), event=detection(d['event'][m,k], score[m,k], net['threshold']))
               for k,m in enumerate(d['valid'].T)]
    complete = np.flatnonzero(src['h'] == 4)
    ids = src['index'][complete]
    suffix = complete[:, None]+np.arange(4)
    if (np.any(src['index'][suffix] != ids[:,None]) or np.any(src['h'][suffix] != np.arange(4,0,-1))):
        raise ValueError('Missing forecast suffix')
    endpoints = predicted[suffix, np.arange(3, -1, -1)]
    return dict(rollout=digest(root/'rollout.json'), receipts=digest(root/'uncertainty.json'), scores=summary,
                adaptive=adaptive(cases, indices(cases), ids, endpoints, score[complete,:3], net['threshold']))


def train(check=True):
    parent = spin.prior.load()
    src = collect()
    d = prepare(src, parent)
    net = store(d, src['key'])
    tune = panel(TUNE, parent)
    calibration = calibrate(net, tune[0])
    result = dict(parent=digest(spin.PARENT), archive=digest(history.DIR/'calibration.npz'),
                  layouts=len(set(src['key'])), windows=d['valid'].sum(0).tolist(),
                  events=(d['valid'] & d['event']).sum(0).tolist(),
                  calibration=calibration, development=report(net, TUNE, *tune))
    print('Calibration', calibration['best'], calibration['mix'], calibration['threshold'], flush=True)
    print('V160', result['development']['scores'][-1], flush=True)
    if check:
        result['historical'] = report(net, CHECK, *panel(CHECK, parent))
        print('V164', result['historical']['scores'][-1], flush=True)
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
        compare(dict(**result, weights=digest(path)), read(meta), 'V167 memory')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--dry', action='store_true')
    main(**vars(cli.parse_args()))
