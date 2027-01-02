"""V176. Learn paired third-push effects and observational continuation values."""
from argparse import ArgumentParser
from collections import defaultdict

import numpy as np

from carry_lab import returns_fit as multistep
from choice_lab import returns_fit as actor
from evidence_lab import returns_fit as safety
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from pulse_lab import returns_fit as paired
from repeat_lab.credit_fit import decision
from . import returns as model

SOURCE = model.ROOT.parent/'branches/audit.json'
REPORT = model.ROOT/'fit.json'
SEED = 176013
RIDGE = multistep.RIDGE
HISTORY = {'v161': 'evidence', 'v165': 'carry', 'v172': 'pulse'}
groups = multistep.groups


def historical():
    """V172's safety and rehearsal sets, extended with the non-test V172 pairs."""
    history, inputs, archive = paired.historical()
    key = 'pulse/branches/audit.json'
    path = model.ROOT.parents[1]/key
    inputs[key] = digest(path)
    for g in groups(read(path)['rows']):
        if g['stage'] != 'holdout' and g['target'] and len(g['rows']) == 2:
            archive.append(dict(g, key='v172/'+g['key']))
    return history, inputs, archive


def cohort(key):
    return key.split('/')[0] if key.startswith(tuple(v+'/' for v in HISTORY)) else 'v176'


def retention(previous, current):
    result = multistep.retention(previous, current)
    checks = {}
    for version in sorted({cohort(r['key']) for r in previous}):
        checks[version] = multistep.retention(*(
            [r for r in panel if cohort(r['key']) == version] for panel in (previous, current)))
    result.update(cohorts=checks, accepted=result['accepted'] and all(
        r['accepted'] for r in checks.values()))
    return result


def select(cases, archive, history, single):
    """Select only on calibration. Keep successes, safety and the per-start floor."""
    targets = [g for g in archive+cases if g['target'] and len(g['rows']) == 2]
    cal = [g for g in targets if g['stage'] == 'calibration']
    if not any(cohort(g['key']) == 'v176' for g in cal):
        raise ValueError('No complete calibration targets')
    chosen = retained = None
    accepted = 0
    stages = []
    for k in range(1, actor.ROUNDS+1):
        memory = [g for g in targets if g['stage'] == 'train' and
                  (cohort(g['key']) != 'v176' or g['first_round'] <= k)]
        net, projection = paired.train(memory, history, SEED+k, single)
        if retained is None:
            retained = evaluate(net, cal, 'norl', first_only=single)
        trials = []
        for scale in model.SCALES:
            trial = evaluate(dict(net, scale=np.array(scale)), cal, first_only=single)
            trials.append(dict(scale=scale, metrics=actor.metrics(trial), floor=multistep.floor(trial),
                               retention=retention(retained, trial)))
        best = max(trials, key=lambda c: (c['retention']['accepted'], c['floor'],
                                         c['metrics']['return_gain'], -abs(c['scale']-1.)))
        net['scale'] = np.array(best['scale'])
        if best['retention']['accepted']:
            chosen, accepted = net, k
            retained = evaluate(net, cal, first_only=single)
        stages.append(dict(round=k, memory=[g['key'] for g in memory],
                           calibration=[g['key'] for g in cal], projection=projection,
                           candidates=trials, scale=best['scale'], retention=best['retention'],
                           latest_accepted=accepted))
    active = bool(accepted and any(r['choice'] for r in retained))
    # The unchanged research candidate is still scored. The live router checks active.
    return net if chosen is None else chosen, stages, accepted, active


def evaluate(net, cases, mode='full', first_only=False):
    """Preserve V172's decision ledger while using exactly the deployed V176 rule."""
    rows = []
    for g in cases:
        estimates = (model.estimates(net, g['x'], mode) if g['target'] else
                     [model.default('other body') for _ in range(2)])
        b = estimates[1]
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
                             risk=[s['contact_risk'] for s in estimates], upper=[s['risk_upper'] for s in estimates],
                             predicted=[b[k] for k in ('immediate', 'future', 'terminal')],
                             outcomes=[arm['breach'] for arm in r['arms']],
                             components=g['parts'][j].tolist(), returns=g['parts'][j].sum(1).tolist()))
    return rows


def suffixes(z, log, arm):
    """Rebuild the pre-contact coordinates and the realized return from each stop."""
    actions, obs, ticks = z['actions'], z['observed'], z['ticks']
    if not 3 <= len(actions) <= 5 or len(actions) != len(ticks)-1:
        raise ValueError('Expected an executed third command')
    steps = multistep.motion(z, 1)
    last = steps[-1]
    np.testing.assert_allclose([last['gap_mm'], last['peak_mm']], [arm['final_mm'], arm['peak_mm']],
                               atol=1.e-6, rtol=0.)
    if not np.array_equal(actions[2], arm['command']):
        raise ValueError('Wrong source assignment')
    # Match V165's terminal term and stage rewards exactly at the third decision.
    gap = 1000.*np.linalg.norm(z['state'][ticks[1], 0, :2].astype(float)-z['goal'])
    scores = []
    for step in steps:
        d, zmax = step['gap_mm'], step['peak_mm']
        short = max(0., step['along_mm']-10.-30.*(5-step['push']))
        scores.append(.16*np.tanh((gap-d)/35.)-.08*np.tanh(abs(step['side_mm'])/18.)
                      -.10*np.tanh(short/20.)-.10*np.clip((zmax-12.)/8., 0., 1.))
        gap = d
    terminal = multistep.reward(arm)[2]
    history, out = [], {}
    for k, action in enumerate(actions):
        if k:
            x = decision(z, log, k, history, obs[0])
            future = sum(multistep.GAMMA**j*s for j, s in enumerate(scores[k:], 1))
            parts = np.array([scores[k-1], future, terminal])
            if k == 2:
                np.testing.assert_allclose(x, arm['x'], atol=1.e-8, rtol=0.)
                np.testing.assert_allclose(parts, multistep.reward(arm), atol=1.e-6, rtol=0.)
            elif (not x[27:29].any() and
                  (arm['first_breach'] is None or arm['first_breach'] > ticks[k])):
                out[k+1] = x, parts
        history.append((obs[k], action, obs[k+1], log['hand_impulse_Ns'][k]))
    return out


def observations(cases, archive, inputs):
    """Replay audited target contacts. An unissued command never gets a label."""
    files = {}
    result = {push: [] for push in model.OBSERVED}
    for g in archive+cases:
        if len(g['rows']) != 2 or not g['target']:
            continue
        version = cohort(g['key'])
        folder = (SOURCE.parent if version == 'v176' else
                  model.ROOT.parents[1]/HISTORY[version]/'branches')
        if folder not in files:
            files[folder] = read(folder/'audit.json')['files']
        for r in g['rows']:
            for i, arm in enumerate(r['arms']):
                stem = f"{r['split']}/full-{2*r['index']+i:03d}"
                for suffix in ('.npz', '.json'):
                    name = stem+suffix
                    if digest(folder/name) != files[folder][name]:
                        raise ValueError('Changed observation archive')
                    if version != 'v176':
                        inputs[HISTORY[version]+'/branches/'+name] = files[folder][name]
                with np.load(folder/(stem+'.npz'), allow_pickle=False) as data:
                    z = {k: data[k] for k in ('ticks', 'observed', 'actions', 'goal', 'state')}
                log = read(folder/(stem+'.json'))
                for push, (x, parts) in suffixes(z, log, arm).items():
                    result[push].append(dict(key=g['key'], stage=g['stage'], repeat=r['repeat'],
                                             first_round=g['first_round'] if version == 'v176' else 1,
                                             x=x, parts=parts, breach=float(arm['breach'])))
    return result


def collect(rows, push):
    if push not in model.OBSERVED:
        raise ValueError('Expected an observational stage')
    starts = defaultdict(list)
    for i, r in enumerate(rows):
        starts[r['key']].append(i)
    x = np.array([r['x'] for r in rows])
    parts = np.array([r['parts'] for r in rows])
    breach = np.array([r['breach'] for r in rows])
    if (not rows or x.shape != (len(rows), 65) or parts.shape != (len(rows), 3)
            or not np.isfinite(x).all() or not np.isfinite(parts).all()
            or np.any(x[:, 0] != 6-push) or x[:, 27:29].any()
            or not np.isin(breach, [0., 1.]).all()):
        raise ValueError('Invalid observed continuation')
    blocks = list(starts.values())
    mass = np.empty(len(x))
    for ids in blocks:
        mass[ids] = 1./len(ids)
    return blocks, mass, x, parts, breach


def observed_train(rows, push, seed):
    """Equal mass per layout. Bootstrap layouts, then one actual suffix per draw."""
    blocks, mass, x, y, breach = collect(rows, push)
    if len(blocks) < 4 or any(r['stage'] != 'train' for r in rows):
        raise ValueError('Insufficient or mixed training starts')
    rng = np.random.default_rng(seed)
    n = len(blocks)
    bag = rng.integers(0, n, (model.MEMBERS, n))
    sizes = np.array([len(ids) for ids in blocks])
    start = np.cumsum(sizes)-sizes
    idx = np.concatenate(blocks)[start[bag]+rng.integers(sizes[bag])]
    states, design = model.state(x), model.design(x)
    z = np.column_stack((states, design))[idx]
    t = z.transpose(0, 2, 1)
    critic = np.linalg.solve(t@z+RIDGE*np.eye(z.shape[2]), t@y[idx])
    # Compare the executed action to a state-conditioned behavior reference.
    # Both residuals use the same pre-contact-only ridge projection.
    s = states[idx]
    u = s.transpose(0, 2, 1)
    both = np.column_stack((design, y.sum(1)))[idx]
    nuisance = np.linalg.solve(u@s+RIDGE*np.eye(model.N_STATE), u@both)
    residual = both-s@nuisance
    policy, objective = actor.solve(residual[:, :, :-1], residual[:, :, -1])
    w = states.T*mass
    baseline = np.linalg.solve(w@states+RIDGE*np.eye(model.N_STATE), w@y)
    guard = safety.guard([(x[ids], breach[ids]) for ids in blocks], rng)
    layout = np.empty(len(x), dtype=np.int64)
    for i, ids in enumerate(blocks):
        layout[ids] = i
    net = dict(critic=critic, actor=policy, baseline=baseline, enabled=np.array(1.),
               prior_breach=np.array(np.average(breach, weights=mass)), guard=guard,
               contacts=model.coordinates(x), contexts=np.stack([model.context(a) for a in x]),
               cost=breach, layout=layout, price=np.array(model.MIN_PRICE), scale=np.array(1.),
               repeat_sd=np.zeros(len(x)))
    return net, objective


def diagnostic(net, rows, push):
    """Group-weighted on-policy errors only. No alternative outcomes are imputed."""
    if not rows:
        return dict(layouts=0, executions=0)
    blocks, mass, x, y, breach = collect(rows, push)
    values = model.forecast(net, x).mean(1)
    baseline = model.state(x)@net['baseline']
    prob, upper = model.risk(net, x)

    def mse(v):
        return float(np.average(v**2, weights=mass))

    return dict(layouts=len(blocks), executions=len(x),
                return_mse=mse((values-y).sum(1)), baseline_mse=mse((baseline-y).sum(1)),
                component_mse=[mse(v) for v in (values-y).T], brier=mse(prob-breach),
                prior_brier=mse(net['prior_breach']-breach), breaches=int(breach.sum()),
                upper_misses=int(((upper <= .20) & (breach > 0.)).sum()))


def observed_select(rows, push, single):
    """Compare three rounds to a state-only critic and a constant risk predictor."""
    seen = [r for r in rows if not single or not r['repeat']]
    cal = [r for r in seen if r['stage'] == 'calibration']
    if not cal:
        raise ValueError('Missing observed calibration')
    selected, best, retained, stages = None, np.inf, 0, []
    for k in range(1, actor.ROUNDS+1):
        memory = [r for r in seen if r['stage'] == 'train' and r['first_round'] <= k]
        net, value = observed_train(memory, push, SEED+100*push+k)
        block = diagnostic(net, cal, push)
        # Small samples warrant a tolerance, coupled with a smaller price cap.
        ratio = (block['return_mse']+1.e-6)/(block['baseline_mse']+1.e-6)
        extra = block['brier']-block['prior_brier']
        score = block['return_mse']+block['brier']
        accepted = ratio <= 1.10 and extra <= .01 and score <= best
        net['scale'] = np.array(1.5 if ratio > 1. or extra > 0. else 1.)
        if accepted:
            selected, best, retained = net, score, k
        stages.append(dict(round=k, memory=sorted({r['key'] for r in memory}),
                           executions=len(memory), objective=value, calibration=block,
                           scale=float(net['scale']), accepted=accepted, latest_accepted=retained))
    if selected is None:
        selected = dict(net, enabled=np.array(0.))
    # A common diagnostic sample includes all test repeats for either learner.
    partitions = {stage: diagnostic(selected, [
        r for r in (rows if stage == 'holdout' else seen)
        if cohort(r['key']) == 'v176' and r['stage'] == stage], push)
        for stage in ('train', 'calibration', 'holdout')}
    return selected, dict(source='observed', retained_round=retained, enabled=bool(retained),
                          stages=stages, partitions=partitions)


def validate(cases, archive, rows):
    if not any(g['stage'] == 'holdout' and g['target'] for g in cases):
        raise ValueError('Missing held-out targets')
    old = {g['rows'][0]['prefix'] for g in archive}
    if (len(old) != len(archive) or old.intersection(r['prefix'] for r in rows)
            or any(g['stage'] == 'holdout' or cohort(g['key']) == 'v176' for g in archive)):
        raise ValueError('Reused or unpartitioned rehearsal history')


def fit(rows, history, archive, inputs):
    cases = groups(rows)
    validate(cases, archive, rows)
    observations_by_push = observations(cases, archive, inputs)
    networks, reports = {}, {}
    for control in model.CONTROLS:
        single = control == 'norepeat'
        net, stages, k, active = select(cases, archive, history, single)
        details = evaluate(net, cases)
        policy = networks[control] = {3: net}
        auxiliary = {}
        for push, observed in observations_by_push.items():
            policy[push], auxiliary[str(push)] = observed_select(observed, push, single)
        reports[control] = dict(stages=stages, retention_ok=active, retained_round=k,
                                calibration_active=active, stage_models=auxiliary,
                                partitions=multistep.summarize(details))
        if not single:
            reports[control]['rows'] = details
    report = dict(seed=SEED, members=model.MEMBERS, gamma=multistep.GAMMA, ridge=RIDGE,
                  historical_layouts=len(history), rehearsal_layouts=len(archive),
                  norepeat=reports['norepeat'], **reports['full'])
    return networks, report


def run(publish=False):
    if publish and (model.WEIGHTS.exists() or REPORT.exists()):
        raise FileExistsError(REPORT)
    source = digest(SOURCE)
    history, inputs, archive = historical()
    networks, report = fit(read(SOURCE)['rows'], history, archive, inputs)
    if source != digest(SOURCE):
        raise ValueError('Changed intervention audit')
    if publish:
        model.ROOT.mkdir(parents=True, exist_ok=True)
        with model.WEIGHTS.open('xb') as stream:
            np.savez_compressed(stream, **model.pack(networks))
    model.load.cache_clear()
    stored = model.pack(model.load())
    for name, a in model.pack(networks).items():
        np.testing.assert_allclose(a, stored[name], atol=1.e-9, rtol=0.)
    report.update(source=source, history=inputs, weights=digest(model.WEIGHTS))
    if publish:
        save(REPORT, report)
    else:
        compare(report, read(REPORT), 'V176 multi-stage continuation policy')
    print('Memory sizes', [len(s['memory']) for s in report['stages']], 'retained', report['retained_round'])
    print('Observed stages', {p: a['retained_round'] for p, a in report['stage_models'].items()})
    print('Holdout', report['partitions']['holdout'])
    return report


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish', action='store_true')
    run(**vars(cli.parse_args()))
