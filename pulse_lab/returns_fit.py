"""V172. Learn only reproducible action preferences and test each update for forgetting."""
from argparse import ArgumentParser

import numpy as np

from carry_lab import returns_fit as multistep
from choice_lab import returns_fit as actor
from evidence_lab import returns_fit as safety
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import returns as model

SOURCE = model.ROOT.parent/'branches/audit.json'
REPORT = model.ROOT/'fit.json'
SEED = 172013
RIDGE = multistep.RIDGE
groups = multistep.groups
floor = multistep.floor


def historical():
    """Rehearse V161 and V165 without reusing the V168 paired histories."""
    history, inputs, archive = multistep.historical()
    root = model.ROOT.parents[1]
    # The older guard includes V157 contacts. Match both learners on a single
    # realization there, so the ablation has no averaged repeat labels.
    early = [g for g in actor.groups(read(root/'choice/branches/audit.json')['rows'])
             if g['target'] and g['stage'] == 'train']
    offset = len(history)-len(early)
    for i, g in enumerate(early, offset):
        if (g['rows'][0]['repeat'] or not np.array_equal(history[i][0], g['x'])
                or not np.array_equal(history[i][1], safety.observed(g).mean(0))):
            raise ValueError('Changed historical risk labels')
        history[i] = g['x'], safety.observed(g)[0]
    key = 'carry/branches/audit.json'
    inputs[key] = digest(root/key)
    for g in groups(read(root/key)['rows']):
        if g['stage'] != 'holdout' and g['target'] and len(g['rows']) == 2:
            archive.append(dict(g, key='v165/'+g['key']))
    return history, inputs, archive


def stable(labels):
    """Closest point to zero in the observed interval of paired gains."""
    if (labels.ndim != 2 or labels.shape[1] not in (1, 2)
            or not np.isfinite(labels).all()):
        raise ValueError('Need one or two complete returns per layout')
    return np.maximum(0., labels.min(1))+np.minimum(0., labels.max(1))


def train(memory, history, seed, single=False):
    """Learn a robust actor and a three-head critic on matching layout bootstraps."""
    if (len(memory) < 4 or any(g['stage'] != 'train' or not g['target'] or
            len(g['rows']) != 2 for g in memory)):
        raise ValueError('Require complete repeated training pairs')
    if len({g['rows'][0]['prefix'] for g in memory}) != len(memory):
        raise ValueError('Duplicate training start')
    rng = np.random.default_rng(seed)
    n = len(memory)
    x = np.stack([g['x'] for g in memory])
    stop = 1 if single else 2
    parts = np.stack([g['parts'][:stop, 1]-g['parts'][:stop, 0] for g in memory])
    labels = parts.sum(2)
    preference = stable(labels)
    noise = np.zeros(n) if single else labels.std(1, ddof=1)
    flat = x.reshape(-1, 65)
    d = np.diff(model.design(flat).reshape(n, 2, -1), axis=1)[:, 0]
    bag = rng.integers(0, n, (model.MEMBERS, n))
    # Draw identical bootstrap indices under ablation, then discard repeat two.
    run_ids = rng.integers(0, 2, bag.shape)
    if single:
        run_ids.fill(0)
    y = parts[bag, run_ids]
    a = d[bag]
    weight = 1./(1.+(noise[bag]/.60)**2)
    wt = (weight[:, :, None]*a).transpose(0, 2, 1)
    critic = np.linalg.solve(wt@a+RIDGE*np.eye(model.DIM), wt@y)
    policy, objective = actor.solve(a, preference[bag])
    costs = np.stack([safety.observed(g)[:stop].mean(0) for g in memory])
    guard = safety.guard(history+list(zip(x, costs, strict=True)), rng)
    net = dict(critic=critic, actor=policy, contexts=np.stack([model.context(pair[0]) for pair in x]),
               repeat_sd=noise, guard=guard, contacts=model.coordinates(flat), cost=costs.ravel(),
               scale=np.array(1.))
    _, upper = model.risk(net, flat)
    exposure = ((1.+model.high(flat))*upper).reshape(n, 2)
    # Calibrate on signed mean exposure as in V162. Only positive charges survive online.
    projection = safety.project(d@critic.mean(0).sum(1), exposure[:, 1]-exposure[:, 0])
    net['price'] = np.array(projection['price'])
    pi = np.array(projection['alternative_probability'])
    projection.update(objective=objective, measured_gain=float(np.mean(pi*labels.mean(1))),
                      measured_floor=float(np.mean(pi*labels.min(1))),
                      measured_breach_change=float(np.mean(pi*(costs[:, 1]-costs[:, 0]))),
                      stable_positive=int((preference > 0.).sum()),
                      stable_negative=int((preference < 0.).sum()),
                      abstain_labels=int((preference == 0.).sum()))
    return net, projection


def evaluate(net, cases, mode='full', first_only=False):
    """Observe both outcomes only after choosing from pre-contact information."""
    rows = []
    for g in cases:
        pred = (model.estimates(net, g['x'], mode) if g['target'] else
                [model.default('other body') for _ in range(2)])
        b = pred[1]
        pick = int(b['excess'] > 0.)
        for j, r in enumerate(g['rows']):
            if first_only and r['repeat']:
                continue
            a, selected = r['arms'][0], r['arms'][pick]
            rows.append(dict(split=r['split'], source=r['source'], push=3, repeat=r['repeat'],
                             stage=g['stage'], holdout=r['holdout'], target=g['target'], key=g['key'],
                             index=r['index'], support=b['support'], choice=pick, mean=b['mean'],
                             sd=b['sd'], margin=b['margin'], confidence=b['confidence'],
                             repeat_margin=b['repeat_margin'], repeat_support=b['repeat_support'],
                             actor=b['actor'], risk_cost=b['risk_cost'],
                             greedy=int(b['mean'] > 0.), actual=float(g['delta'][j]), baseline=a['success'],
                             selected=selected['success'], prior_breach=a['breach'], breach=selected['breach'],
                             restricted=b['restricted'], high=bool(g['x'][0, 1] >= .355), reason=b['reason'],
                             risk=[s['contact_risk'] for s in pred], upper=[s['risk_upper'] for s in pred],
                             predicted=[b[k] for k in ('immediate', 'future', 'terminal')],
                             outcomes=[arm['breach'] for arm in r['arms']],
                             components=g['parts'][j].tolist(), returns=g['parts'][j].sum(1).tolist()))
    return rows


def cohort(key):
    return key.split('/')[0] if key.startswith(('v161/', 'v165/')) else 'v172'


def retention(previous, current):
    """A gain on new data cannot offset forgetting on an older cohort."""
    result = multistep.retention(previous, current)
    details = {}
    for version in sorted({cohort(r['key']) for r in previous}):
        a, b = ([r for r in panel if cohort(r['key']) == version] for panel in (previous, current))
        details[version] = multistep.retention(a, b)
    result.update(cohorts=details,
                  accepted=result['accepted'] and all(r['accepted'] for r in details.values()))
    return result


def select(cases, archive, history, single):
    targets = [g for g in archive+cases if g['target'] and len(g['rows']) == 2]
    trainable = [g for g in targets if g['stage'] == 'train']
    cal = [g for g in targets if g['stage'] == 'calibration']
    if not any(cohort(g['key']) == 'v172' for g in cal):
        raise ValueError('No complete calibration targets')
    chosen = None
    retained = None
    accepted = 0
    stages = []
    for k in range(1, actor.ROUNDS+1):
        memory = [g for g in trainable if cohort(g['key']) != 'v172' or g['first_round'] <= k]
        net, projection = train(memory, history, SEED+k, single)
        if retained is None:
            retained = evaluate(net, cal, 'norl', first_only=single)
        candidates = []
        for scale in model.SCALES:
            trial = evaluate(dict(net, scale=np.array(scale)), cal, first_only=single)
            candidates.append(dict(scale=scale, metrics=actor.metrics(trial), floor=floor(trial),
                                   retention=retention(retained, trial)))
        best = max(candidates, key=lambda c: (c['retention']['accepted'], c['floor'],
                                              c['metrics']['return_gain'], -abs(c['scale']-1.)))
        net['scale'] = np.array(best['scale'])
        if best['retention']['accepted']:
            chosen, accepted = net, k
            retained = evaluate(net, cal, first_only=single)
        stages.append(dict(round=k, memory=[g['key'] for g in memory],
                           calibration=[g['key'] for g in cal], projection=projection,
                           candidates=candidates, scale=best['scale'], retention=best['retention'],
                           latest_accepted=accepted))
    # Research comparisons may exercise a rejected candidate, never deploy it.
    return net if chosen is None else chosen, stages, accepted


def fit(rows, history, archive):
    cases = groups(rows)
    if not any(g['stage'] == 'holdout' and g['target'] for g in cases):
        raise ValueError('Missing held-out targets')
    prefixes = {r['prefix'] for r in rows}
    if any(g['rows'][0]['prefix'] in prefixes for g in archive):
        raise ValueError('Rehearsal overlaps new decisions')
    if (any(g['stage'] == 'holdout' or cohort(g['key']) == 'v172' for g in archive)
            or len({g['rows'][0]['prefix'] for g in archive}) != len(archive)):
        raise ValueError('Reused or unpartitioned rehearsal history')
    net, stages, k = select(cases, archive, history, False)
    single, controls, j = select(cases, archive, history, True)
    details = evaluate(net, cases)
    # An unchanged calibration policy is safe to keep for research, but provides
    # no empirical support for bringing a new policy into the live router.
    active = bool(k and any(r['choice'] for r in evaluate(
        net, [g for g in archive+cases if g['target'] and len(g['rows']) == 2
              and g['stage'] == 'calibration'])))
    report = dict(seed=SEED, members=model.MEMBERS, gamma=multistep.GAMMA, ridge=RIDGE, stages=stages,
                  retention_ok=active, retained_round=k, calibration_active=active, historical_layouts=len(history),
                  rehearsal_layouts=len(archive), partitions=multistep.summarize(details), rows=details,
                  norepeat=dict(stages=controls, retained_round=j,
                                partitions=multistep.summarize(evaluate(single, cases))))
    return dict(full=net, norepeat=single), report


def run(publish=False):
    if publish and (model.WEIGHTS.exists() or REPORT.exists()):
        raise FileExistsError(REPORT)
    source = digest(SOURCE)
    history, inputs, archive = historical()
    networks, report = fit(read(SOURCE)['rows'], history, archive)
    if source != digest(SOURCE):
        raise ValueError('Changed intervention audit')
    if publish:
        model.ROOT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(model.WEIGHTS, **model.pack(networks))
    model.prior.load.cache_clear()
    stored = model.pack(model.load())
    for name, a in model.pack(networks).items():
        np.testing.assert_allclose(a, stored[name], atol=1.e-9, rtol=0.)
    report.update(source=source, history=inputs, weights=digest(model.WEIGHTS))
    if publish:
        save(REPORT, report)
    else:
        compare(report, read(REPORT), 'V172 conservative continuation policy')
    print('Memory sizes', [len(s['memory']) for s in report['stages']], 'retained', report['retained_round'])
    print('Holdout', report['partitions']['holdout'])
    return report


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish', action='store_true')
    run(**vars(cli.parse_args()))
