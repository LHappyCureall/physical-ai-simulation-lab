"""V171. Compare two third-push forecasts across paired physical repetitions."""
from argparse import ArgumentParser

import numpy as np

from anchor_lab.spin_timing import comparison
from evidence_lab.spin_refresh import detection
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import compare, read
from refine_lab.score_metrics import indices
from stage_lab import windows as base
from . import branches, spin
from .spin_fit import distance, targets
from .spin_rollout import matched_volume


def groups(rows):
    """Retain only complete repeated 2 x 2 assignments with a fixed two-push prefix."""
    by_start = {}
    for row in rows:
        if row['push'] != 3 or row['repeat'] not in (0, 1):
            raise ValueError('Expected a third-push repetition')
        by_start.setdefault((row['split'], row['source']), []).append(row)
    if len({g[0]['prefix'] for g in by_start.values()}) != len(by_start):
        raise ValueError('Reused prefix')
    for group in by_start.values():
        group.sort(key=lambda r:r['repeat'])
        if ([r['repeat'] for r in group] != [0, 1] or group[0]['prefix'] != group[1]['prefix']
                or group[0]['tick'] != group[1]['tick']):
            raise ValueError('Inconsistent repetition')
        if not all(r['eligible'] for r in group):
            continue
        if any(len(r['arms']) != 2 for r in group):
            raise ValueError('Incomplete assignments')
        for a, b in zip(group[0]['arms'], group[1]['arms'], strict=True):
            np.testing.assert_array_equal(a['command'], b['command'])
        yield group


def precontact(cache, net, layout, plan, observed, actions, ticks, impulses, goal):
    """The predictor only receives information available when push three starts."""
    if (len(observed) != 3 or len(actions) != 3 or len(ticks) != 3 or
            ticks[0] != 0 or len(impulses) != ticks[-1] or np.any(np.diff(ticks) <= 0)):
        raise ValueError('Require exactly two earlier contacts and one proposed command')
    past = spin.history_from(observed, actions[:2], impulses, ticks, 2)
    mu, mass, hand = plan['estimated_friction'], plan['estimated_mass'], past[-1][-1]
    command = actions[2:3]
    state = observed[2]
    f = plan['horizon']['finalists'][plan['horizon']['selected']]
    np.testing.assert_array_equal(command[0], f['commands'][0])
    guide = base.project(cache, layout, state, observed[0], goal, command, plan['hypotheses'],
                         mu, mass, hand, f['body'])[0]
    props = np.array([[mu, mass, hand]])
    s = spin.signals(net['prior'], state[None], command[None], guide[None], props,
                     layout[0][None], np.array([len(layout[0])]))
    o = spin.observe(*spin.pack(past, state), props)
    return s, spin.predict(net, s, o)


def score(net, s, new, truth):
    old = new['parent']
    v159 = old['parent']['parent']
    turn = np.degrees(spin.wrap(spin.yaw(truth)-s['initial139']))
    label = targets(s, v159, truth)
    return dict(event=bool(label.item()), turn_deg=float(turn.item()),
                v159_deg=float(distance(v159['quaternion'], truth).item()),
                v167_deg=float(distance(old['quaternion'], truth).item()),
                v171_deg=float(distance(new['quaternion'], truth).item()),
                probability=float(new['refresh_score'].item()),
                v167_threshold=float(net['prior']['threshold']),
                v171_threshold=float(new['trigger_threshold'].item()),
                v167_alarm=bool(old['refresh_requested'].item()),
                v171_alarm=bool(new['refresh_requested'].item()))


def example(root, cache, net, layout, r, side):
    j = 2*r['index']+side
    stem = root/r['split']/f'full-{j:03d}'
    log = read(stem.with_suffix('.json'))
    plan = log['plans'][2]
    exp = plan['experiment']
    if (log['case'] != j or log['split'] != r['split'] or exp['side'] != side
            or exp['source'] != r['source'] or exp['repeat'] != r['repeat']
            or exp['assigned'] != plan['horizon']['selected'] or exp['push'] != 3):
        raise ValueError('Unexpected assignment')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
        ticks = z['ticks']
        cmd = z['actions'][:3]
        np.testing.assert_array_equal(cmd[2], r['arms'][side]['command'])
        if ticks[2] != r['tick'] or ticks[3] <= ticks[2] or int(z['hz']) != 240:
            raise ValueError('Unexpected physical boundary')
        s, new = precontact(cache, net, layout, plan, z['observed'][:3], cmd, ticks[:3],
                            z['paddle'][:ticks[2]], z['goal'])
        # Validate V167 against what V168 actually issued. Labels use the third
        # boundary, even if the next approach later aborted with extra motion.
        issued = plan['descent128']['rows'][exp['assigned']]
        old = spin.prior.detail(new['parent'], 0)
        for k in ('refresh_score', 'memory_shift_deg', 'memory_risk', 'memory_support'):
            np.testing.assert_allclose(old[k], issued[k], atol=1.e-5, rtol=0., err_msg=k)
        if issued['refresh_requested'] != old['refresh_requested']:
            raise ValueError('V168 issued a different trigger')
        truth = z['state'][ticks[3], 0, 3:7].astype(float)[None, None]
        return score(net, s, new, truth)


def paired_repeats(first, second):
    """A new image stream may change the outcome but not the pre-contact estimate."""
    for key in ('probability', 'v167_threshold', 'v171_threshold'):
        np.testing.assert_allclose(first[key], second[key], atol=1.e-6, rtol=0.)
    if any(first[k] != second[k] for k in ('v167_alarm', 'v171_alarm')):
        raise ValueError('Prediction differs between matched histories')
    return dict(same_label=first['event']==second['event'], runs=[first, second])


def summarize(rows):
    if not rows:
        raise ValueError('No matched third-push repeats')
    ids = np.repeat(np.arange(len(rows)), 4)
    draws = indices(rows)
    pairs = [a for r in rows for a in r['commands']]
    runs = [q for a in pairs for q in a['runs']]
    def column(k):
        return np.array([a[k] for a in runs])
    events = column('event')
    score = column('probability')
    old, new = column('v167_deg'), column('v171_deg')
    doubled = events.reshape(-1, 2)
    both = doubled.all(1)
    any_event = doubled.any(1)
    summary = dict(layouts=len(rows), commands=len(pairs), executions=len(runs),
                   labels_agree=int((both == any_event).sum()), both_event=int(both.sum()),
                   neither_event=int((~any_event).sum()), mixed=int((any_event & ~both).sum()),
                   rotation_deg=comparison(ids, old, new, draws),
                   worse_repeat_deg=comparison(ids[::2], old.reshape(-1,2).max(1),
                                                new.reshape(-1,2).max(1), draws),
                   events_only_deg=comparison(ids[events], old[events], new[events], draws),
                   matched_volume=matched_volume(events, score, column('v171_threshold')))
    for version in ('v167', 'v171'):
        alarm = column(version+'_alarm')[::2]
        summary[version] = dict(**detection(events, score, column(version+'_threshold')),
                                both_event_captured=int((both & alarm).sum()),
                                any_event_captured=int((any_event & alarm).sum()))
    return summary


def evaluate(root=branches.ROOT):
    audit = read(root/'audit.json')
    for name, expected in audit['files'].items():
        path = (branches.old.ROOT/'paired'/name.removeprefix('source/') if
                name.startswith('source/') else root/name)
        if digest(path) != expected:
            raise ValueError('Changed intervention input '+name)
    net = spin.load()
    cache = base.planner.load_models(base.robot.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(), engine=base.Verifier(base.V33_WEIGHTS, workers=1))
    rows, layouts = [], {}
    try:
        for group in groups(audit['rows']):
            a = group[0]
            scene = a['split']
            if scene not in layouts:
                folder = root/scene
                meta = read(folder/'manifest.json')
                layouts[scene] = base._scan(folder/'scan.npz', meta['scan_sha256'])[2]
            commands = [paired_repeats(*(example(root, cache, net, layouts[scene], r, side)
                                         for r in group)) for side in (0, 1)]
            rows.append(dict(split=scene, case=a['source'], prefix=a['prefix'], commands=commands))
    finally:
        cache['engine'].close()
    if len(rows)*2 != len(audit['repeats']):
        raise ValueError('Missing matched assignments')
    return dict(archive=digest(root/'audit.json'), weights=digest(spin.DIR/'weights.npz'),
                parent=digest(spin.PARENT), bootstrap=BOOTSTRAP, seed=SEED,
                all=summarize(rows), scenes={s:summarize([r for r in rows if r['split']==s])
                                            for s in layouts}, rows=rows)


def historical():
    """Equal request volume and paired uncertainty on the V168 holdout only."""
    from .spin_fit import CHECK, delta, evaluate as angles, panel
    net = spin.load()
    d, src, cases = panel(CHECK, net['prior'])
    used = src['h'] == 4
    before = distance(d['q'], d['actual'])[used, 3]
    after = angles(d, delta(net, d))[used, 3]
    thresholds = spin.trigger(net, d['urgency'])[:, 0]
    return dict(rotation_deg=comparison(src['index'][used], before, after, indices(cases)),
                thresholds=[float(thresholds.min()), float(thresholds.max())],
                matched_volume=matched_volume(d['event'][:, 0], d['score'][:, 0], thresholds))


def main(publish=False, holdout=False):
    if holdout:
        print(historical())
        return
    dest = spin.DIR/'repeated.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    result = evaluate()
    if publish:
        save(dest, result)
    else:
        compare(result, read(dest), 'V171 repeated third contacts')
    print(result['all'])


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--publish', action='store_true')
    mode.add_argument('--holdout', action='store_true')
    main(**vars(cli.parse_args()))
