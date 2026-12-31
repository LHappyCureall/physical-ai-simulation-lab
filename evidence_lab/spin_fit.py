"""V163. Train from historical pushes, set a request budget, then open V160."""
from argparse import ArgumentParser

import numpy as np

from choice_lab import spin_windows as history
from descent_lab import spin_timing
from finale_lab.spin_fit import INPUTS, distance
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from refine_lab.score_metrics import indices
from . import spin
from .spin_refresh import adaptive, detection

REQUEST_RATE = .20
SOURCE = history.DIR.parent


def targets(s, p, truth):
    """Large yaw increments or severe V159 endpoint misses define an event."""
    heading = spin.yaw(truth)
    turns = np.degrees(spin.wrap(np.diff(heading, axis=1, prepend=s['initial139'])))
    errors = distance(p['quaternion'], truth)
    return (abs(turns) > spin.TAIL) | (errors > spin.TAIL)


def prepare(data, parent):
    """Collect causal features in bounded batches. Only targets read realized poses."""
    batches = []
    for start in range(0, len(data['h']), 256):
        ix = slice(start, start+256)
        s = spin.signals(parent, *(data[k][ix] for k in INPUTS))
        o = spin.observe(*(data[k][ix] for k in spin.PAST), data['props'][ix])
        p = spin.prior.predict(parent, s, o)
        event, angle = spin.features(s, o, p)
        truth = data['actual'][ix, :, 0, 3:]
        residual = np.degrees(spin.wrap(spin.yaw(truth)-spin.yaw(p['quaternion'])))
        batches.append(dict(event=event, angle=angle, actual=truth, q=p['quaternion'],
                            residual=residual, target=targets(s, p, truth)))
    return {k: np.concatenate([r[k] for r in batches]) for k in batches[0]}


def fit(d, mask, adapt):
    """Train the event detector, then adapt to out-of-training V159 residuals."""
    event = d['event'][mask]
    center = event.mean(0)
    span = event.std(0).clip(.01)
    x = np.column_stack((np.ones(len(event)), ((event-center)/span).clip(-5., 5.)))
    y = d['target'][mask]
    beta = np.zeros(x.shape[1])
    beta[0] = spin.prior.logit(y.mean())
    penalty = 12.*np.eye(len(beta))
    penalty[0, 0] = 0.

    def objective(b):
        v = x@b
        return np.sum(np.logaddexp(0., v)-v*y)+.5*b@penalty@b

    for _ in range(20):
        p = spin.sigmoid(x@beta)
        h = (x.T*(p*(1.-p)))@x+penalty
        step = np.linalg.solve(h, x.T@(p-y)+penalty@beta)
        cost = objective(beta)
        for j in range(12):
            proposal = beta-step*(.5**j)
            if objective(proposal) <= cost:
                beta = proposal
                break
        if np.linalg.norm(step) < 1.e-9:
            break
    net = dict(center=center, span=span, bias=beta[0], hazard=beta[1:])
    # V152 follows the parent network's training period. Shrink sparse estimates.
    raw = spin.logits(net, d['event'])
    adjustment = np.zeros(4)
    for _ in range(8):
        p = spin.sigmoid(raw+adjustment)
        curvature = (p*(1.-p)*adapt).sum(0)+8.
        adjustment -= (((p-d['target'])*adapt).sum(0)+8.*adjustment)/curvature
    net['intercept'] = adjustment
    # Signed features have zero center so reflecting them reverses the correction.
    angle = d['angle'][adapt]
    net['scale'] = np.sqrt((angle**2).mean(0)).clip(.01)
    x = (angle/net['scale']).clip(-5., 5.)
    risk = spin.score(net, d['event'])[adapt]
    x = np.column_stack((x, x*risk[:, None]))
    y = d['residual'][adapt]
    b = np.zeros(x.shape[1])
    for _ in range(16):
        # A four-degree Huber transition downweights rare, ambiguous flips.
        weights = 4./np.maximum(4., abs(x@b-y))
        h = (x.T*weights)@x+100.*np.eye(len(b))
        b = np.linalg.solve(h, x.T@(weights*y))
    net['regular'], net['extreme'] = np.split(b, 2)
    return net


def evaluate(net, d):
    risk = spin.score(net, d['event'])
    angle = np.radians(net['gain']*spin.residual(net, d['angle'], risk))
    return distance(spin.rotate(d['q'], angle), d['actual']), risk


def calibrate(net, d, mask):
    # Use *all* issued first steps on V156 for the online request budget.
    risk = spin.score(net, d['event'])
    net['threshold'] = np.quantile(risk[mask[:, 0], 0], 1.-REQUEST_RATE)
    grid = np.linspace(0., 1., 9)
    losses = []
    for gain in grid:
        error, _ = evaluate(dict(net, gain=gain), d)
        excess = (error-spin.TAIL).clip(0.)
        losses.append([float(np.mean((error+.25*excess)[mask[:, j], j])) for j in range(4)])
    net['gain'] = grid[np.mean(losses, axis=1).argmin()]
    return dict(grid=grid.tolist(), losses=losses, gain=float(net['gain']),
                threshold=float(net['threshold']), request_rate=REQUEST_RATE)


def summarize(net, d, mask):
    current, risk = evaluate(net, d)
    previous = distance(d['q'], d['actual'])
    plain, _ = evaluate(dict(net, extreme=np.zeros_like(net['extreme'])), d)

    def stats(error):
        return dict(mean_deg=float(error.mean()), below_ten=int((error < 10.).sum()),
                    severe=int((error > spin.TAIL).sum()))

    return [dict(v159=stats(previous[m, k]), v163=stats(current[m, k]),
                 no_extreme=stats(plain[m, k]),
                 event=detection(d['target'][m, k], risk[m, k], net['threshold']))
            for k, m in enumerate(mask.T)]


def masks(data):
    group = np.array([name.split('/')[0] for name in data['key']])
    if np.isin(group, ['choice', 'evidence']).any():
        raise ValueError('Held-out layout found in training archive')
    valid = np.arange(4) < data['h'][:, None]
    return dict(fit=~np.isin(group, ['belief', 'steady'])[:, None] & valid,
                adapt=(group == 'belief')[:, None] & valid, tune=(group == 'steady')[:, None] & valid)


def historical(net, parent):
    """Read V160 full-arm commands only after model and thresholds are frozen."""
    audit = read(SOURCE/'rollout.json')
    if audit['weights'] != digest(spin.PARENT):
        raise ValueError('Unknown historical model')
    files = read(SOURCE/'uncertainty.json')['files']
    cases = audit['paired']['full']['cases']
    if sorted((c['split'], c['case']) for c in cases) != [
            (s, i) for s in ('east', 'high', 'low', 'west') for i in range(27)]:
        raise ValueError('Incomplete V160 panel')
    for path, expected in files.items():
        if digest(SOURCE/path) != expected:
            raise ValueError(f'Changed V160 input {path}')
    rows, _ = spin_timing.records(SOURCE, cases)
    src = {k: np.stack([r[k] for r in rows]) for k in (*INPUTS, *spin.PAST, 'actual', 'h', 'index')}
    data = prepare(src, parent)
    valid = src['h'][:, None] > np.arange(4)
    prior_error = distance(data['q'], data['actual'])
    issued = [w['rotation_after_deg'] for r in rows for w in r['windows']]
    np.testing.assert_allclose(prior_error[valid], issued, rtol=0., atol=1.e-5)
    error, scores = evaluate(net, data)
    complete = np.flatnonzero(src['h'] == 4)
    ids = src['index'][complete]
    suffix = complete[:, None]+np.arange(4)
    if (np.any(src['index'][suffix] != ids[:, None]) or
            np.any(src['h'][suffix] != np.arange(4, 0, -1))):
        raise ValueError('Missing V160 suffix')
    endpoints = error[suffix, np.arange(3, -1, -1)]
    return dict(rollout=digest(SOURCE/'rollout.json'), receipts=digest(SOURCE/'uncertainty.json'),
                scores=summarize(net, data, valid),
                adaptive=adaptive(cases, indices(cases), ids, endpoints, scores[complete, :3],
                                  net['threshold']))


def train(check=True):
    parent = spin.prior.load()
    src = history.join(history.checked(history.DIR))
    groups = masks(src)
    data = prepare(src, parent)
    net = fit(data, groups['fit'], groups['adapt'])
    calibration = calibrate(net, data, groups['tune'])
    scores = {key: summarize(net, data, m) for key, m in groups.items()}
    for name, summary in scores.items():
        print(name, [s['v163']['mean_deg'] for s in summary])
    print('Gain and request threshold', net['gain'], net['threshold'], flush=True)
    result = dict(parent=digest(spin.PARENT), archive=digest(history.DIR/'calibration.npz'),
                  layouts={k: len(set(src['key'][m[:, 0]])) for k, m in groups.items()},
                  calibration=calibration, scores=scores)
    if check:
        result['historical'] = historical(net, parent)
        audit = result['historical']['adaptive']
        print('V160 full, matched restarts', audit['restarts'], audit['open_vs_adaptive'])
    return net, result


def main(publish=False, dry=False):
    path, meta = spin.DIR/'weights.npz', spin.DIR/'fit.json'
    if publish and (dry or path.exists() or meta.exists()):
        raise FileExistsError(path)
    net, report = train(check=not dry)
    if publish:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **net, parent=report['parent'])
        save(meta, dict(**report, weights=digest(path)))
    elif not dry:
        existing = spin.load(path)
        for key, value in net.items():
            np.testing.assert_allclose(value, existing[key], atol=1.e-7, rtol=0.)
        compare(dict(**report, weights=digest(path)), read(meta), 'V163 learning')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--dry', action='store_true')
    main(**vars(cli.parse_args()))
