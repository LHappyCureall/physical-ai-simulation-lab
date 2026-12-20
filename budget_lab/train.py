"""Sequential V58–59 value regression and execution-feedback policy gradients."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import learn

ROOT = learn.ROOT
DEST = ROOT/'learning'
STAGES = ('seed', 'round1', 'round2')
GAMMA = .94


@dataclass
class Decision:
    x: np.ndarray
    selected: int
    target: float
    behavior: np.ndarray
    key: str
    stroke: int


def returns(state, ticks, goal):
    xy = state[:, :, :2].astype(float)
    if not np.isfinite(xy).all() or ticks[0] != 0 or ticks[-1] != len(xy)-1 or (np.diff(ticks) <= 0).any():
        raise ValueError('Incomplete trajectory')
    miss = np.linalg.norm(xy[ticks, 0]-goal, axis=1)
    peak = np.linalg.norm(xy[:, 1:]-xy[0, 1:], axis=-1).max()
    breach = bool(peak > .020)
    success = bool(miss[-1] <= .010 and not breach)
    r = .18*np.clip((miss[:-1]-miss[1:])/.060, -1., 1.)-.035
    if len(r):
        r[-1] += (1. if success else -.30-min(.45, max(0., miss[-1]-.010)*8.))-.55*breach
        for k in range(len(r)-2, -1, -1):
            r[k] += GAMMA*r[k+1]
    return r, success, breach


def behavior(pool, selected, valid, p):
    """Verify the logged distribution against the acquisition rule, including duplicate prefixes."""
    if (p.shape != (len(pool),) or not np.isfinite(p).all() or (p < 0.).any()
            or p[selected] <= 0. or not np.isclose(p[valid].sum(), 1.)):
        raise ValueError('Invalid behavior distribution')
    costs = np.array([r['cost_m'] for r in pool])
    best = min(valid, key=costs.__getitem__)
    candidates = [i for i in valid if costs[i] <= costs[best]+.018]
    prefixes = [tuple(pool[i]['commands'][0]) for i in candidates]
    mass = np.exp((costs[best]-costs[candidates])/.010)
    mass /= [prefixes.count(cmd) for cmd in prefixes]
    expected = np.zeros_like(p)
    expected[candidates] = .65*mass/mass.sum()
    expected[best] += .35
    np.testing.assert_allclose(p, expected, rtol=0., atol=1.e-10)
    return p[valid]


def read_trial(stem, files, *, online=None, fork=False):
    key = stem.relative_to(ROOT.parent).as_posix()
    files[key] = [digest(stem.with_suffix(s)) for s in ('.npz', '.json')]
    log = read(stem.with_suffix('.json'))
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
        obs, actions, goal = z['observed'], z['actions'], z['goal']
        target, success, breach = returns(z['state'], z['ticks'], goal)
    if len(target) != len(actions) or len(obs) != len(actions)+1 or len(actions) > 5:
        raise ValueError('Missing execution evidence')
    rows = []
    begin = log['fork_index'] if fork else 1
    for k in range(begin, begin+1 if fork else len(actions)):
        plan = log['plans'][k]['horizon']
        pool = plan['finalists']
        valid = [i for i, r in enumerate(pool) if r['feasible']]
        pick = plan['selected']
        selected = valid.index(pick)
        np.testing.assert_allclose(actions[k], pool[pick]['commands'][0], atol=1.e-7, rtol=0.)
        x = learn.features(obs[k], obs[0], goal, 5-k, [pool[i] for i in valid])
        p = np.empty(0)
        if online is not None:
            raw = np.asarray(plan['learning']['behavior_p'], float)
            p = behavior(pool, pick, valid, raw)
            expected = [[pool[j]['value'], pool[j]['logit']] for j in valid]
            np.testing.assert_allclose(learn.forward(online, x)[1], expected, atol=1.e-6, rtol=1.e-5)
        rows.append(Decision(x, selected, float(target[k]), p, key, k))
    return rows, success, breach


def history(files):
    train, held = [], []
    for name, count in [('passage', 52), ('continual', 54), ('terminal', 54)]:
        for split in ('low', 'high'):
            folder = ROOT.parent/name/'paired'/split
            for i in range(count):
                records, _, _ = read_trial(folder/f'full-{i:03d}', files)
                (train if i < count-8 else held).extend(records)
    return train, held


def initialize():
    rng = np.random.default_rng(58011)
    return {k: rng.normal(0., .12 if k == 'w' else .035, shape) if len(shape) == 2 else np.zeros(shape)
            for k, shape in learn.SHAPES.items()}


def pack(rows):
    count = np.array([len(r.x) for r in rows])
    start = count.cumsum()-count
    chosen = start+np.array([r.selected for r in rows])
    return (np.vstack([r.x for r in rows]), start, np.repeat(np.arange(len(rows)), count),
            chosen, np.array([r.target for r in rows]))


def distribution(logits, start, group):
    p = np.exp(logits-np.maximum.reduceat(logits, start)[group])
    return p/np.add.reduceat(p, start)[group]


def assessment(net, rows):
    x, start, group, chosen, y = pack(rows)
    out = learn.forward(net, x)[1]
    p = distribution(out[:, 1], start, group)
    err = out[chosen, 0]-y
    return dict(rows=len(rows), rmse=float(np.sqrt((err**2).mean())),
                mae=float(abs(err).mean()), mean_return=float(y.mean()),
                policy_nll=float(-np.log(p[chosen].clip(1.e-9)).mean()),
                selected_score=float(out[chosen, 0].mean()))


def gradient(net, reference, rows, pairs):
    x, start, group, chosen, target = pack(rows)
    hidden, out = learn.forward(net, x)
    p = distribution(out[:, 1], start, group)
    ref = learn.forward(reference, x)[1]
    # Stop-gradient advantage relative to all feasible competitors.
    baseline = np.add.reduceat(out[:, 0]*p, start)
    advantage = np.clip(target-baseline, -1., 1.)
    weight = .20+.55*advantage
    for i, row in enumerate(rows):
        if not row.behavior.size:
            continue
        # A residual softmax around the logged behavior. At stage start it
        # equals the distribution that actually generated the selected action.
        ids = slice(start[i], start[i]+len(row.x))
        shift = out[ids, 1]-ref[ids, 1]
        score = row.behavior*np.exp(shift-shift.max())
        prob = score/score.sum()
        p[ids] = prob
        ratio = prob[row.selected]/row.behavior[row.selected]
        advantage[i] = np.clip(row.target-prob@out[ids, 0], -1., 1.)
        weight[i] = np.clip(ratio, .25, 2.)*advantage[i]
    delta = np.zeros_like(out)
    delta[chosen, 0] = (out[chosen, 0]-target).clip(-1., 1.)
    delta[:, 1] = p*weight[group]
    delta[chosen, 1] -= weight
    delta /= len(rows)
    if pairs:
        extra = np.vstack([r.x[r.selected] for pair in pairs for r in pair])
        h, pred = learn.forward(net, extra)
        gap = np.array([a.target-b.target for a, b in pairs])
        logit = pred[::2, 1]-pred[1::2, 1]
        slope = -.15*np.clip(gap, -1., 1.)/(1.+np.exp(np.sign(gap)*logit))/len(gap)
        pref = np.zeros_like(pred)
        pref[::2, 1], pref[1::2, 1] = slope, -slope
        x, hidden, delta = np.vstack((x, extra)), np.vstack((hidden, h)), np.vstack((delta, pref))
    dh = (delta@net['v'].T)*(1.-hidden**2)
    return dict(w=x.T@dh+.002*net['w'], b=dh.sum(0),
                v=hidden.T@delta+.002*net['v'], c=delta.sum(0))


def fit(source, replay, fresh, pairs, stage):
    rng = np.random.default_rng(58021+STAGES.index(stage))
    net = {k: v.copy() for k, v in source.items()}
    m, v = ({k: np.zeros_like(a) for k, a in net.items()} for _ in range(2))
    steps, lr = (300, .003) if stage == 'seed' else (96, .0008)
    trace = []
    for step in range(1, steps+1):
        def sample(data, size):
            return [data[i] for i in rng.integers(len(data), size=size)]
        batch = sample(replay, 40)+sample(fresh, 24) if fresh else sample(replay, 64)
        grads = gradient(net, source, batch, sample(pairs, 12) if pairs else [])
        for k, g in grads.items():
            m[k] = .9*m[k]+.1*g
            v[k] = .999*v[k]+.001*g*g
            net[k] -= lr*(m[k]/(1.-.9**step))/(np.sqrt(v[k]/(1.-.999**step))+1.e-8)
        if step % (steps//4) == 0:
            trace.append(dict(step=step, replay=assessment(net, replay),
                              new=assessment(net, fresh) if fresh else None))
    return net, trace


def exploration(stage, files):
    from . import robot
    if stage not in ('round1', 'round2'):
        raise ValueError('Only V59 acquisition episodes may enter adaptation')
    modes, specs, schedule = robot.protocol(stage)
    checkpoint = DEST/STAGES[STAGES.index(stage)-1]/'weights.npz'
    model = learn.load(checkpoint)
    rows, successes, breaches = [], 0, 0
    if tuple(modes) != ('explore',) or set(specs) != {'low', 'high'}:
        raise ValueError('Wrong exploration population')
    for split in ('low', 'high'):
        folder = ROOT/stage/split
        manifest = read(folder/'manifest.json')
        expected = [f'explore-{i:03d}' for i in range(specs[split][1])]
        if (manifest['recordings'] != expected or manifest['seed'] != specs[split][0]
                or manifest['block'] != stage or manifest['split'] != split
                or manifest['model_sha256'] != digest(checkpoint)):
            raise ValueError('Wrong acquisition seed or roster')
        for i, (initial, goal, _) in enumerate(schedule(split)):
            stem = folder/expected[i]
            with np.load(stem.with_suffix('.npz'), allow_pickle=False) as data:
                np.testing.assert_allclose(data['initial'], initial, atol=1.e-7, rtol=0.)
                np.testing.assert_allclose(data['goal'], goal, atol=1.e-7, rtol=0.)
            trial, success, breach = read_trial(stem, files, online=model)
            rows.extend(trial)
            successes += int(success)
            breaches += int(breach)
    if not rows:
        raise ValueError('Acquisition has no executed post-probe push')
    p = [float(row.behavior[row.selected]) for row in rows]
    return rows, dict(decisions=len(rows), successes=successes, breaches=breaches,
                      mixed=sum(np.count_nonzero(row.behavior) > 1 for row in rows),
                      selected_probability=p)


def available():
    """Only include complete branch pairs from training layouts. Freeze the list per stage."""
    from .branch import DESIGN
    keys = []
    for split, cases in DESIGN.items():
        folder = ROOT/'branches'/split
        for case, _ in cases:
            if case >= 46:
                continue
            if all((folder/f'{mode}-{case:03d}.{ext}').is_file()
                   for mode in ('factual', 'alternative') for ext in ('npz', 'json')):
                keys.append([split, case])
    return keys


def paired_data(keys, files, replay):
    from .branch import DESIGN
    if len(set(map(tuple, keys))) != len(keys):
        raise ValueError('Repeated fork')
    pairs, outcomes = [], []
    for split, case in keys:
        if split not in DESIGN or case not in dict(DESIGN[split]) or not 0 <= case < 46:
            raise ValueError('Unexpected fork or retention leak')
        folder = ROOT/'branches'/split
        k = dict(DESIGN[split])[case]-1
        source = f'terminal/paired/{split}/full-{case:03d}'
        parent, = [r for r in replay if r.key == source and r.stroke == k]
        h = read(ROOT.parent/(source+'.json'))['plans'][k]['horizon']
        pool = h['finalists']
        valid = [j for j, r in enumerate(pool) if r['feasible']]
        factual = h['selected']
        alternative = min((j for j in valid if pool[j]['body'] == 0 and pool[j]['peak_mm'] <= 20.
                           and pool[j]['commands'][0] != pool[factual]['commands'][0]),
                          key=lambda j: pool[j]['base_cost_m'])
        pair, details = [], dict(split=split, case=case, stroke=k)
        for mode, selected in [('factual', factual), ('alternative', alternative)]:
            stem = folder/f'{mode}-{case:03d}'
            log = read(stem.with_suffix('.json'))
            if (log['fork_index'], log['case'], log['mode']) != (k, case, mode):
                raise ValueError('Incorrect V57 branch identity')
            child = log['plans'][k]['horizon']
            if child['selected'] != selected or child['finalists'] != pool:
                raise ValueError('Changed V57 candidates or selection')
            rows, success, breach = read_trial(stem, files, fork=True)
            row, = rows
            if row.selected != valid.index(selected):
                raise ValueError('Wrong branch action')
            # Use the common pre-intervention frame for both action features.
            row.x = parent.x
            pair.append(row)
            details[mode] = dict(index=selected, target=row.target, success=success, breach=breach)
        pairs.append(tuple(pair))
        outcomes.append(details)
    return pairs, outcomes


def continuation(stage, files, replay, publish):
    prior = STAGES[STAGES.index(stage)-1]
    prev = DEST/prior
    frozen = read(prev/'training.json')
    if frozen['stage'] != prior or digest(prev/'weights.npz') != frozen['hashes']['weights']:
        raise ValueError('Changed warm start')
    source = learn.load(prev)
    if prior != 'seed':
        older, _ = exploration(prior, files)
        # Historical replay is off-policy. The behavior-ratio update is only for fresh actions.
        for row in older:
            row.behavior = np.empty(0)
        replay.extend(older)
    fresh, stats = exploration(stage, files)
    keys = available() if publish else read(DEST/stage/'training.json')['details']['branches']
    pairs, outcomes = paired_data(keys, files, replay)
    if any(files.get(k) != h for k, h in frozen['inputs'].items()):
        raise ValueError('Prior input missing or changed')
    # Replay both fork actions once per pair. The common prefix and suffix are never replayed.
    replay.extend(action for pair in pairs for action in pair)
    return source, fresh, pairs, dict(previous=prior, warm_start=digest(prev/'weights.npz'),
                                      branches=keys, outcomes=outcomes, acquisition=stats)


def train(stage, publish):
    out = DEST/stage
    if publish and out.exists():
        raise FileExistsError(out)
    files = {}
    replay, held = history(files)
    previous, fresh, pairs, details = initialize(), [], [], {}
    if stage != 'seed':
        previous, fresh, pairs, details = continuation(stage, files, replay, publish)
    candidate, trace = fit(previous, replay, fresh, pairs, stage)
    before, after = [assessment(net, held) for net in (previous, candidate)]
    issues = []
    if stage != 'seed':
        for metric, slack in [('rmse', .015), ('policy_nll', .040)]:
            if after[metric] > before[metric]+slack:
                issues.append(metric)
    deployed = previous if issues else candidate
    report = dict(stage=stage, inputs=files, gamma=GAMMA, replay=len(replay), fresh=len(fresh),
                  preferences=len(pairs), details=details, trace=trace, before=before, candidate=after,
                  rollback=issues, deployed=assessment(deployed, held), hashes={})
    if publish:
        out.mkdir(parents=True)
    for name, net in [('candidate', candidate), ('weights', deployed)]:
        file = out/(name+'.npz')
        if publish:
            np.savez_compressed(file, **net)
        for k, a in learn.load(file).items():
            np.testing.assert_allclose(a, net[k], atol=1.e-7, rtol=1.e-5)
        report['hashes'][name] = digest(file)
    if publish:
        save(out/'training.json', report)
    else:
        compare(report, read(out/'training.json'), 'budget fitting')
    print(stage, 'replay', len(replay), 'new', len(fresh), 'forks', len(pairs),
          'rollback', issues, 'deployed', report['deployed'], flush=True)


def alignment(split, case, push):
    """Compare the two restored states and their common V56 parent without fitting."""
    from . import branch
    paths = [branch.source(split, case)]+[
        ROOT/'branches'/split/f'{name}-{case:03d}' for name in branch.MODES]
    frames, pools = [], []
    for stem in paths:
        pools.append(read(stem.with_suffix('.json'))['plans'][push-1]['horizon']['finalists'])
        with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
            tick = z['ticks'][push-1]
            frame = {k: z[k][tick].astype(float) for k in ('state', 'q', 'tcp')}
            frame['observed'] = z['observed'][push-1].astype(float)
            frames.append(frame)
    if not pools[0] == pools[1] == pools[2]:
        raise ValueError('V57 did not preserve the original finalists')

    def error(a, b):
        def pose(key):
            x, y = a[key], b[key]
            q, r = x[:, 3:7], y[:, 3:7]
            norm = np.linalg.norm
            dots = np.abs((q*r).sum(1))/(norm(q, axis=1)*norm(r, axis=1))
            return (float(1000*norm(x[:, :3]-y[:, :3], axis=1).max()),
                    float(np.degrees(2*np.arccos(dots.clip(0., 1.))).max()))
        xyz, angle = pose('state')
        camera, rotation = pose('observed')
        return dict(center_mm=xyz, angle_deg=angle, camera_mm=camera, camera_deg=rotation,
                    q=float(abs(a['q']-b['q']).max()), tcp_mm=float(1000*abs(a['tcp']-b['tcp']).max()),
                    twist=float(abs(a['state'][:, 7:]-b['state'][:, 7:]).max()))
    return (error(frames[0], frames[1]), error(frames[0], frames[2]), error(frames[1], frames[2]))


def audit(publish=False):
    """Additional post-training diagnostics on a frozen release."""
    from . import branch
    path = DEST/'checks.json'
    if publish and path.exists():
        raise FileExistsError(path)
    original, restored = [], []
    for split, cases in branch.DESIGN.items():
        for case, push in cases:
            a, b, pair = alignment(split, case, push)
            original.extend([a, b])
            restored.append(pair)
    def maxima(values):
        return {k: max(v[k] for v in values) for k in values[0]}
    files = {}
    replay, held = history(files)
    first = learn.load(DEST/'seed')
    keys = read(DEST/'round2/training.json')['details']['branches']
    if keys != available():
        raise ValueError('Unaccounted V57 training pairs')
    pairs, _ = paired_data(keys, files, replay)
    diagnostics = {}
    for stage in STAGES:
        folder = DEST/stage
        net = learn.load(folder)
        record = read(folder/'training.json')
        compare(digest(folder/'weights.npz'), record['hashes']['weights'], 'budget checkpoint')
        compare(assessment(net, held), record['deployed'], 'retention')
        gap = np.array([a.target-b.target for a, b in pairs])
        # Diagnostic preferences on the training pairs are in-sample after adaptation.
        diff = np.array([learn.forward(net, a.x)[1][a.selected]-learn.forward(net, b.x)[1][b.selected]
                         for a, b in pairs])
        diagnostics[stage] = dict(checkpoint=record['hashes']['weights'],
                                  log=digest(folder/'training.json'), pairs=len(pairs),
                                  preferred_by_value=int((gap*diff[:, 0] > 0.).sum()),
                                  preferred_by_logit=int((gap*diff[:, 1] > 0.).sum()))
        if stage != 'seed':
            fresh, _ = exploration(stage, files)
            diagnostics[stage]['before'] = assessment(first, fresh)
            diagnostics[stage]['after'] = assessment(net, fresh)
        first = net
    result = dict(stages=diagnostics, matched=len(restored), original=maxima(original),
                  between_branches=maxima(restored))
    print(result)
    if publish:
        save(path, result)
    else:
        compare(result, read(path), 'budget audit')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--stage', choices=STAGES)
    action.add_argument('--audit', action='store_true')
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    if args.audit:
        audit(args.publish)
    else:
        train(args.stage, args.publish)
