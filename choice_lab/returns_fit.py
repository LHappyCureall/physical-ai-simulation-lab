"""V158. Rehearse historical interventions with a paired KL-regularized policy gradient."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import returns as model

SOURCE = model.ROOT.parent/'branches/audit.json'
REPORT = model.ROOT/'fit.json'
SEED = 158013
TEMPERATURE = .25
RIDGE = 2.
ROUNDS = 3


def groups(rows):
    """Assign layouts before excluding unexecuted interventions. Repeats stay together."""
    pairs = {}
    for r in rows:
        key = r['split'], r['source']
        branch = pairs.setdefault(key, {})
        if r['push'] != 3 or r['repeat'] not in (0, 1) or r['repeat'] in branch:
            raise ValueError('Wrong horizon or duplicate execution')
        branch[r['repeat']] = r
    if not pairs or len({g[0]['prefix'] for g in pairs.values() if 0 in g}) != len(pairs):
        raise ValueError('Reused decision history or missing original')
    out = []
    for scene in sorted({s for s, _ in pairs}):
        ids = sorted(i for s, i in pairs if scene == s)
        for index, source in enumerate(ids):
            entry = pairs[scene, source]
            held = index%4 == 3
            stage = 'holdout' if held else ('calibration' if index%8 == 6 else 'train')
            if any(r['holdout'] != held or r['prefix'] != entry[0]['prefix'] for r in entry.values()):
                raise ValueError('Inconsistent layout assignment or history')
            usable = [r for r in entry.values() if r['eligible']]
            if not usable:
                continue
            usable.sort(key=lambda r: r['repeat'])
            arms = [r['arms'] for r in usable]
            x = np.array([[a['x'] for a in pair] for pair in arms], dtype=float)
            y = np.array([[a['value'] for a in pair] for pair in arms], dtype=float)
            bodies = [a['body'] for pair in arms for a in pair]
            if (x.shape != (len(arms), 2, 65) or not np.isfinite(x).all() or not np.isfinite(y).all()
                    or np.any(x[:, :, 0] != 3.) or len(set(bodies)) != 1 or bodies[0] not in (0, 1, 2)
                    or not np.array_equal(x[:, :, 27:29], np.broadcast_to(
                        [bodies[0] == 1, bodies[0] == 2], x[:, :, 27:29].shape))
                    or not np.allclose(x, x[0], rtol=1.e-7, atol=1.e-8)
                    or not np.allclose(x[0, :, :27], x[0, 0, :27], rtol=0., atol=1.e-8)):
                raise ValueError('Mismatched intervention features')
            out.append(dict(key=f'{scene}/{source:03d}', stage=stage, rows=usable, x=x[0],
                            target=bodies[0] == 0, first_round=1+ROUNDS*index//len(ids),
                            delta=y[:, 1]-y[:, 0]))
    return out


def objective(weights, features, reward):
    """Exact expected return above uniform minus KL and an L2 penalty, for each actor."""
    value = np.einsum('mnd,md->mn', features, weights)
    logit = value/TEMPERATURE
    p = .5*(1.+np.tanh(.5*logit))
    kl = p*logit-np.logaddexp(0., logit)+np.log(2.)
    score = np.sum((p-.5)*reward-TEMPERATURE*kl, axis=1)-.5*RIDGE*(weights*weights).sum(1)
    grad = np.einsum('mnd,mn->md', features, p*(1.-p)*(reward-value)/TEMPERATURE)
    return score, grad-RIDGE*weights


def solve(features, reward):
    """Precondition by the quadratic curvature at uniform action probabilities."""
    w = np.zeros((len(features), model.DIM))
    h = RIDGE*np.eye(model.DIM)+(.25/TEMPERATURE)*(features.transpose(0, 2, 1)@features)
    pre = np.linalg.inv(h)
    score, grad = objective(w, features, reward)
    for _ in range(48):
        if abs(grad).max() < 1.e-8:
            break
        step = np.einsum('mij,mj->mi', pre, grad)
        for _ in range(20):
            new, _ = objective(w+step, features, reward)
            bad = new < score-1.e-12
            if not bad.any():
                break
            step[bad] *= .5
        else:
            raise ValueError('Unstable policy gradient')
        w += step
        score, grad = objective(w, features, reward)
    if not np.isfinite(w).all() or np.any(score < -1.e-9):
        raise ValueError('Invalid policy improvement objective')
    return w, float(score.mean())


def train(memory, seed):
    """Bootstrap unique decisions, then draw a realization inside each sampled decision."""
    if len(memory) < 4 or any(g['stage'] != 'train' or not g['target'] for g in memory):
        raise ValueError('Expected target training decisions only')
    x = np.stack([g['x'] for g in memory])
    features = model.design(x.reshape(-1, 65)).reshape(len(x), 2, -1)
    d = features[:, 1]-features[:, 0]
    y = np.array([[g['delta'][0], g['delta'][-1]] for g in memory])
    noise = np.array([abs(g['delta'][1]-g['delta'][0])/np.sqrt(2.) if len(g['delta']) == 2
                      else -1. for g in memory])
    if not (noise >= 0.).any():
        raise ValueError('Training stage needs a repeated target layout')
    rng = np.random.default_rng(seed)
    bag = rng.integers(0, len(x), size=(model.MEMBERS, len(x)))
    actor, value = solve(d[bag], y[bag, rng.integers(0, 2, size=bag.shape)])
    return dict(actor=actor, scale=np.array(1.), repeat_sd=noise,
                contexts=np.stack([model.context(row[0]) for row in x])), value


def evaluate(net, cases, mode='full'):
    """Binary intervention policy. An abstention preserves the original command."""
    result = []
    for g in cases:
        if g['target']:
            stats = model.estimates(net, g['x'], mode)[1]
        else:
            stats = dict(excess=0., mean=0., sd=0., margin=0., support=False, confidence=0.)
        pick = int(stats['excess'] > 0.)
        for r, delta in zip(g['rows'], g['delta'], strict=True):
            a, b = r['arms'][0], r['arms'][pick]
            # The online stats are centered. For a pair report alternative minus original.
            result.append(dict(split=r['split'], source=r['source'], push=3, repeat=r['repeat'],
                               stage=g['stage'], holdout=r['holdout'], target=g['target'],
                               key=g['key'], index=r['index'], support=stats['support'],
                               choice=pick, mean=2.*stats['mean'], sd=2.*stats['sd'],
                               margin=2.*stats['margin'], confidence=stats['confidence'],
                               greedy=int(stats['mean'] > 0.), actual=float(delta),
                               baseline=a['success'], selected=b['success'],
                               prior_breach=a['breach'], breach=b['breach']))
    return result


def metrics(rows):
    """Give each layout the same weight, including when both realizations survived."""
    layouts = {}
    for r in rows:
        layouts.setdefault(r['key'], []).append(r)
    if not layouts:
        raise ValueError('No eligible comparisons')
    gain = np.mean([np.mean([r['actual']*r['choice'] for r in group]) for group in layouts.values()])
    return dict(layouts=len(layouts), executions=len(rows), switches=sum(r['choice'] for r in rows),
                baseline=sum(r['baseline'] for r in rows), selected=sum(r['selected'] for r in rows),
                baseline_breaches=sum(r['prior_breach'] for r in rows),
                breaches=sum(r['breach'] for r in rows), return_gain=float(gain))


def retention(previous, current):
    if (not previous or [(r['key'], r['repeat']) for r in previous]
            != [(r['key'], r['repeat']) for r in current]):
        raise ValueError('Mismatched calibration panel')
    lost = [b['key'] for a, b in zip(previous, current) if a['selected'] and not b['selected']]
    unsafe = [b['key'] for a, b in zip(previous, current) if not a['breach'] and b['breach']]
    change = metrics(current)['return_gain']-metrics(previous)['return_gain']
    return dict(lost=lost, new_breaches=unsafe, return_change=change,
                accepted=not lost and not unsafe and change >= -1.e-12)


def fit(rows):
    sets = groups(rows)
    trainable = [g for g in sets if g['stage'] == 'train' and g['target']]
    calibration = [g for g in sets if g['stage'] == 'calibration' and g['target']]
    if not calibration or not any(g['stage'] == 'holdout' and g['target'] for g in sets):
        raise ValueError('Missing withheld targets')
    previous = None
    accepted = 0
    stages = []
    for k in range(1, ROUNDS+1):
        memory = [g for g in trainable if g['first_round'] <= k]
        net, objective_mean = train(memory, SEED+k)
        if previous is None:
            previous = evaluate(net, calibration, 'norl')
        candidates = []
        for scale in model.SCALES:
            trial = evaluate(dict(net, scale=np.array(scale)), calibration)
            candidates.append(dict(scale=scale, metrics=metrics(trial), retention=retention(previous, trial)))
        # Prefer retaining all earlier correct decisions, then measured return.
        # Tie breaks favor the central setting and then the larger margin.
        best = max(candidates, key=lambda c: (c['retention']['accepted'], c['metrics']['return_gain'],
                                              -abs(c['scale']-1.), c['scale']))
        net['scale'] = np.array(best['scale'])
        if best['retention']['accepted']:
            previous = evaluate(net, calibration)
            accepted = k
        stages.append(dict(round=k, memory=[g['key'] for g in memory],
                           repeats=int((net['repeat_sd'] >= 0.).sum()), objective=objective_mean,
                           candidates=candidates, scale=best['scale'], retention=best['retention'],
                           latest_accepted=accepted))
    # Preserve the final learner for controlled research. Its retention flag
    # is evaluated independently of the published holdout scores.
    details = evaluate(net, sets)
    partitions = {s: metrics([r for r in details if r['stage'] == s])
                  for s in ('train', 'calibration', 'holdout')}
    return net, dict(seed=SEED, members=model.MEMBERS, temperature=TEMPERATURE, ridge=RIDGE,
                     stages=stages, retention_ok=accepted == ROUNDS, partitions=partitions, rows=details)


def run(publish=False):
    source = digest(SOURCE)
    net, report = fit(read(SOURCE)['rows'])
    if source != digest(SOURCE):
        raise ValueError('Changed intervention audit')
    if publish:
        model.ROOT.mkdir(parents=True, exist_ok=True)
        if model.WEIGHTS.exists() or REPORT.exists():
            raise FileExistsError(REPORT)
        np.savez_compressed(model.WEIGHTS, **net)
    model.load.cache_clear()
    stored = model.load()
    for name, a in net.items():
        np.testing.assert_allclose(a, stored[name], atol=1.e-9, rtol=0.)
    report.update(source=source, weights=digest(model.WEIGHTS))
    if publish:
        save(REPORT, report)
    else:
        compare(report, read(REPORT), 'V158 policy improvement')
    print('Rounds', [(s['round'], len(s['memory']), s['scale'], s['latest_accepted'])
                     for s in report['stages']])
    print('Retention', report['retention_ok'])
    print(report['partitions'])
    return report


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish', action='store_true')
    run(**vars(cli.parse_args()))
