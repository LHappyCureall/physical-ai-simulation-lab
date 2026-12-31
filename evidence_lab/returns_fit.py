"""V162. Learn third-push action contrasts from two executions per arm and state."""
from argparse import ArgumentParser
from collections import defaultdict

import numpy as np

from choice_lab import returns_fit as previous
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import returns as model

SOURCE = model.ROOT.parent/'branches/audit.json'
REPORT = model.ROOT/'fit.json'
SEED = 162013
RIDGE = 1.5
TEMPERATURE = .20
BUDGET = .0025


def groups(rows):
    """Require both assignments, including failed preflights, before excluding any."""
    repeats = defaultdict(set)
    for r in rows:
        repeats[r['split'], r['source']].add(r['repeat'])
        for a in r['arms']:
            if a['success'] and a['breach']:
                raise ValueError('Success cannot include a breach')
    if any(ids != {0, 1} for ids in repeats.values()):
        raise ValueError('Missing a repeat assignment')
    # Assign the fourth of each four layouts to holdout, the seventh of eight
    # to calibration. The original prefix, body and input checks still apply.
    return previous.groups(rows)


def observed(g):
    return np.array([[a['breach'] for a in r['arms']] for r in g['rows']], float)


def historical():
    """Older trials inform safety only. Keep all arms of a layout in one bootstrap unit."""
    from repeat_lab.credit_fit import decision
    root = model.ROOT.parents[1]
    inputs, history = {}, []
    for name, baseline in [('repeat', 'v144'), ('belief', 'v148')]:
        panel = root/name
        for receipt in ('sources', 'paired'):
            key = f'{name}/scores/{receipt}.json'
            inputs[key] = digest(root/key)
        hashes = read(panel/'scores/sources.json')
        for r in read(panel/'scores/paired.json')['cases']:
            arms, labels = [], []
            for mode in (baseline, 'full'):
                stem = f"paired/{r['split']}/{mode}-{r['case']:03d}"
                for ext in ('.json', '.npz'):
                    if digest(panel/(stem+ext)) != hashes[stem+ext]:
                        raise ValueError('Changed risk history')
                log = read(panel/(stem+'.json'))
                first = r[mode]['first_breach']
                if len(log['actions']) < 3 or (first is not None and first <= log['ticks'][2]):
                    continue
                with np.load(panel/(stem+'.npz')) as trace:
                    z = {k: trace[k] for k in ('observed', 'goal', 'actions')}
                obs = z['observed']
                h = [(obs[i], z['actions'][i], obs[i+1], log['hand_impulse_Ns'][i]) for i in (0, 1)]
                x = decision(z, log, 2, h, obs[0])
                if not x[27:29].any():
                    arms.append(x)
                    labels.append(r[mode]['breach'])
            if arms:
                history.append((np.stack(arms), np.array(labels, float)))
    key = 'choice/branches/audit.json'
    inputs[key] = digest(root/key)
    for g in previous.groups(read(root/key)['rows']):
        if g['target'] and g['stage'] == 'train':
            history.append((g['x'], observed(g).mean(0)))
    return history, inputs


def guard(history, rng):
    """Regularized logistic regression on grouped resamples of executed actions."""
    x = model.hazard(np.vstack([a for a, _ in history]))
    y = np.concatenate([b for _, b in history])
    n = len(history)
    sizes = np.array([len(a) for a, _ in history])
    if (len(y) != len(x) or not np.isfinite(y).all() or (y < 0.).any() or (y > 1.).any()):
        raise ValueError('Invalid contact labels')
    # Every layout receives one unit of mass, divided across its observed arms.
    counts = rng.multinomial(n, np.full(n, 1./n), size=model.MEMBERS)
    weights = np.repeat(counts/sizes, sizes, axis=1)
    reg = np.diag(np.r_[.20, np.full(model.RISK_DIM-1, 1.5)])
    prior = np.zeros(model.RISK_DIM)
    prior[0] = -3.
    w = np.tile(prior, (model.MEMBERS, 1))
    for _ in range(32):
        p = .5+.5*np.tanh(.5*(w@x.T))
        grad = ((p-y)*weights)@x+(w-prior)@reg
        if abs(grad).max() < 1.e-8:
            return w
        h = reg+x.T@((weights*p*(1.-p))[:, :, None]*x)
        step = np.linalg.solve(h, grad[:, :, None])[:, :, 0]
        w -= step/np.maximum(1., abs(step@x.T).max(1, keepdims=True)/2.)
    raise ValueError('Risk optimizer failed to converge')


def project(delta, cost):
    """Solve KL-regularized improvement with a cap on added mean contact exposure."""
    if (delta.ndim != 1 or not len(delta) or delta.shape != cost.shape
            or not np.isfinite([delta, cost]).all()):
        raise ValueError('Invalid intervention values')

    def policy(price):
        return .5+.5*np.tanh(.5*(delta-price*cost)/TEMPERATURE)

    def exposure(price):
        return float(np.mean(policy(price)*cost))

    lo = hi = model.MIN_PRICE
    if exposure(lo) > BUDGET:
        while exposure(hi) > BUDGET:
            hi *= 2.
            if not np.isfinite(hi):
                raise ValueError('Cannot satisfy the exposure budget')
        for _ in range(48):
            mid = (lo+hi)*.5
            if exposure(mid) > BUDGET:
                lo = mid
            else:
                hi = mid
    return dict(price=hi, unconstrained=exposure(0.), projected=exposure(hi),
                alternative_probability=policy(hi).tolist())


def train(memory, history, seed):
    """Bootstrap layouts, then sample one paired execution inside each layout."""
    if (len(memory) < 4 or any(g['stage'] != 'train' or not g['target']
                               or len(g['rows']) != 2 for g in memory)):
        raise ValueError('Need complete repeated training decisions')
    rng = np.random.default_rng(seed)
    x = np.stack([g['x'] for g in memory])
    labels = np.stack([g['delta'] for g in memory])
    noise = labels.std(1, ddof=1)
    n = len(x)
    flat = x.reshape(-1, 65)
    d = np.diff(model.design(flat).reshape(n, 2, -1), axis=1)[:, 0]
    # Removing the state intercept by differencing makes each label a causal
    # contrast on this pair. Discount inconsistent effects before ridge fitting.
    ids = rng.integers(0, n, size=(model.MEMBERS, n))
    y = labels[ids, rng.integers(0, 2, size=ids.shape)]
    precision = 1./(1.+(noise[ids]/.60)**2)
    a = d[ids]
    wt = (precision[:, :, None]*a).transpose(0, 2, 1)
    actor = np.linalg.solve(wt@a+RIDGE*np.eye(model.DIM), wt@y[:, :, None])[:, :, 0]
    costs = np.stack([observed(g).mean(0) for g in memory])
    guard_data = history+list(zip(x, costs, strict=True))
    net = dict(actor=actor, contexts=np.stack([model.context(pair[0]) for pair in x]),
               repeat_sd=noise, guard=guard(guard_data, rng), contacts=model.coordinates(flat),
               cost=costs.ravel(), scale=np.array(1.))
    _, upper = model.risk(net, flat)
    exposure = ((1.+model.high(flat))*upper).reshape(n, 2)
    projection = project(d@actor.mean(0), exposure[:, 1]-exposure[:, 0])
    net['price'] = np.array(projection['price'])
    pi = np.array(projection['alternative_probability'])
    projection.update(measured_return_change=float(np.mean(pi*labels.mean(1))),
                      measured_breach_change=float(np.mean(pi*(costs[:, 1]-costs[:, 0]))))
    return net, projection


def evaluate(net, cases, mode='full'):
    """Binary policy on a matched pair. Repeated outcomes never change its decision."""
    rows = []
    for g in cases:
        if g['target']:
            scores = model.estimates(net, g['x'], mode)
        else:
            scores = [dict(excess=0., mean=0., sd=0., margin=0., support=False, confidence=0.,
                           contact_risk=0., risk_upper=0., restricted=False)]*2
        b = scores[1]
        pick = int(b['excess'] > 0.)
        for r, delta in zip(g['rows'], g['delta'], strict=True):
            a, selected = r['arms'][0], r['arms'][pick]
            rows.append(dict(split=r['split'], source=r['source'], push=3, repeat=r['repeat'],
                             stage=g['stage'], holdout=r['holdout'], target=g['target'], key=g['key'],
                             index=r['index'], support=b['support'], choice=pick, mean=2.*b['mean'],
                             sd=2.*b['sd'], margin=2.*b['margin'], confidence=b['confidence'],
                             greedy=int(b['mean'] > 0.), actual=float(delta), baseline=a['success'],
                             selected=selected['success'], prior_breach=a['breach'], breach=selected['breach'],
                             restricted=b['restricted'], high=bool(g['x'][0, 1] >= .355),
                             risk=[s['contact_risk'] for s in scores], upper=[s['risk_upper'] for s in scores],
                             outcomes=[arm['breach'] for arm in r['arms']]))
    return rows


def risk_metrics(rows):
    if not rows:
        return None
    y = np.array([r['outcomes'] for r in rows], float)
    p = np.array([r['risk'] for r in rows])
    return dict(actions=y.size, breaches=int(y.sum()), estimated=float(p.sum()),
                brier=float(np.mean((p-y)**2)))


def repeat_metrics(rows):
    """Require the same pass improvement on both runs before counting a repeat win."""
    by_key = defaultdict(list)
    for r in rows:
        by_key[r['key']].append(r)
    pairs = [g for g in by_key.values() if len(g) == 2]
    if any(a['choice'] != b['choice'] for a, b in pairs):
        raise ValueError('One policy gave different decisions on a shared input')
    wins = sum(all(r['selected'] and not r['baseline'] for r in g) for g in pairs)
    losses = sum(all(r['baseline'] and not r['selected'] for r in g) for g in pairs)
    return dict(layouts=len(pairs), incomplete=len(by_key)-len(pairs),
                switches=sum(a['choice'] for a, _ in pairs), wins=wins, losses=losses,
                sign_flips=sum(a['actual']*b['actual'] < 0. for a, b in pairs))


def fit(rows, history):
    cases = groups(rows)
    trainable = [g for g in cases if g['stage'] == 'train' and g['target'] and len(g['rows']) == 2]
    cal = [g for g in cases if g['stage'] == 'calibration' and g['target']]
    if not cal or not any(g['stage'] == 'holdout' and g['target'] for g in cases):
        raise ValueError('Missing withheld targets')
    selected = None
    retained = None
    accepted = 0
    stages = []
    for k in range(1, previous.ROUNDS+1):
        memory = [g for g in trainable if g['first_round'] <= k]
        net, projection = train(memory, history, SEED+k)
        if retained is None:
            retained = evaluate(net, cal, 'norl')
        candidates = []
        for scale in model.SCALES:
            trial = evaluate(dict(net, scale=np.array(scale)), cal)
            candidates.append(dict(scale=scale, metrics=previous.metrics(trial),
                                   retention=previous.retention(retained, trial)))
        best = max(candidates, key=lambda c: (c['retention']['accepted'], c['metrics']['return_gain'],
                                               -abs(c['scale']-1.), c['scale']))
        net['scale'] = np.array(best['scale'])
        if best['retention']['accepted']:
            selected, accepted = net, k
            retained = evaluate(net, cal)
        stages.append(dict(round=k, memory=[g['key'] for g in memory], projection=projection,
                           candidates=candidates, scale=best['scale'], retention=best['retention'],
                           latest_accepted=accepted))
    # Retain the last safe policy after a failed update. If none qualified, the
    # final checkpoint is available only for the controlled research panels.
    if selected is not None:
        net = selected
    details = evaluate(net, cases)
    partitions = {}
    for name in ('train', 'calibration', 'holdout'):
        part = [r for r in details if r['stage'] == name]
        target = [r for r in part if r['target']]
        partitions[name] = dict(**previous.metrics(part), repeats=repeat_metrics(target),
                                risk=risk_metrics(target),
                                high_friction=risk_metrics([r for r in target if r['high']]))
    return net, dict(seed=SEED, members=model.MEMBERS, temperature=TEMPERATURE, ridge=RIDGE,
                     budget=BUDGET, stages=stages, retention_ok=accepted > 0, retained_round=accepted,
                     historical_layouts=len(history), partitions=partitions, rows=details)


def run(publish=False):
    if publish and (model.WEIGHTS.exists() or REPORT.exists()):
        raise FileExistsError(REPORT)
    source = digest(SOURCE)
    history, inputs = historical()
    net, report = fit(read(SOURCE)['rows'], history)
    if source != digest(SOURCE):
        raise ValueError('Changed V161 intervention audit')
    if publish:
        model.ROOT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(model.WEIGHTS, **net)
    model.load.cache_clear()
    stored = model.load()
    for name, a in net.items():
        np.testing.assert_allclose(a, stored[name], atol=1.e-9, rtol=0.)
    report.update(source=source, history=inputs, weights=digest(model.WEIGHTS))
    if publish:
        save(REPORT, report)
    else:
        compare(report, read(REPORT), 'V162 policy improvement')
    print('Memory sizes', [len(s['memory']) for s in report['stages']], 'retained', report['retained_round'])
    print('Holdout', report['partitions']['holdout'])
    return report


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish', action='store_true')
    run(**vars(cli.parse_args()))
