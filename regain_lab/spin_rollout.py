"""V176. Reconstruct issued forecasts, servo requests and matched RGB-D restarts."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from anchor_lab.spin_timing import comparison
from brake_lab.score_protocol import reference_uncertainty, rotation_targets
from brake_lab.spin import between
from brake_lab.spin_replay import refresh_reference
from pulse_lab.spin_rollout import compare_live, verify_hypotheses, matched_volume, recordings
from descent_lab import spin_timing
from lateral_lab import score_rollout as replay
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import compare, read
from refine_lab.score_metrics import indices
from repeat_lab import spin as v148
from unified_lab.arm_score import _scan
from vector_lab.spin_audit import refresh
from . import robot, spin
from .spin_fit import INPUTS, distance, targets, adaptive
from evidence_lab.spin_refresh import detection


def setup():
    bench = SimpleNamespace(WORLD=robot.SPIN, FROZEN=robot.SPIN171,
                            POLICY=robot.v144.POLICY, TERMINAL=robot.v144.TERMINAL)
    cache = replay.setup(bench=bench, model=spin, reference=spin.prior)
    cache.update(history_from=spin.history_from, reference_history=True)
    return cache


def verify_cases(study):
    expected = {(s, i) for s in robot.FAMILIES for i in range(robot.BLOCKS['paired'][1])}
    rows = study['cases']
    if (len(rows) != len(expected) or {(r['split'], r['case']) for r in rows} != expected
            or any(not set(robot.TRIO).issubset(r) for r in rows)):
        raise ValueError('Expected the full V176 paired panel')


def components(root, cases, draws, restarts):
    rows, _ = spin_timing.records(root, cases)
    if not rows:
        return [], dict(layouts=0, rows=[])

    def stack(key):
        return np.stack([r[key] for r in rows])

    net = spin.load()
    s = spin.signals(net['prior'], *(stack(k) for k in INPUTS))
    o = spin.observe(*(stack(k) for k in spin.PAST), stack('props'))
    z = spin.predict(net, s, o)
    p = z['parent']
    # Mask only inputs to the new heads. Preserve V171 and all trigger decisions.
    blind = spin.predict(net, s, dict(o, mask=np.zeros_like(o['mask'])), parent=p)
    plain = spin.predict(spin.uniform(net), s, o, parent=p)
    truth = stack('actual')[:, :, 0, 3:]
    old, new, no_eye, no_extreme = (distance(m['quaternion'], truth) for m in (p, z, blind, plain))
    event = targets(s, p['parent']['parent']['parent'], truth)
    def without(head):
        alt = dict(net, **{head:np.zeros(spin.WIDTH)})
        return distance(spin.predict(alt, s, o, parent=p)['quaternion'], truth)

    no_increment, no_endpoint = without('increment'), without('endpoint')
    turns = np.degrees(spin.wrap(np.diff(spin.yaw(truth), axis=1, prepend=s['initial139'])))
    profile = stack('profile')
    reversal, switches = spin.reversed_spin(profile), between(profile)
    inputs = stack('index')
    scene = np.array([c['split'] for c in cases])[inputs]
    logs = {}
    frames = np.zeros((len(rows), 2), int)
    for i, row in enumerate(rows):
        j = row['index']
        case = cases[j]
        if j not in logs:
            logs[j] = read(root/'paired'/case['split']/f"full-{case['case']:03d}.json")
        k = len(case['windows'])+1-row['h']
        stream = logs[j]['events'][k]
        extra = verify_hypotheses(logs[j]['plans'][k], spin.detail(z, i), stream)
        frames[i] = len(stream), extra

    horizons = stack('h')
    report = []
    for k in range(4):
        ok = horizons > k
        issued = [r['windows'][k] for r in rows if r['h'] > k]
        for values, field in ((old, 'rotation_reference_deg'), (new, 'rotation_after_deg'),
                              (p['prob'], 'tail_reference_prob'), (z['prob'], 'tail_prob')):
            np.testing.assert_allclose(values[ok, k], [w[field] for w in issued], rtol=0., atol=1.e-5)

        def stats(mask):
            idx = np.flatnonzero(mask & ok)
            if not len(idx):
                return dict(windows=0)
            ids = inputs[idx]
            a, b = old[idx, k], new[idx, k]
            changes = z['correction'][idx, k]
            sensor = changes-blind['correction'][idx, k]
            out = dict(windows=len(idx), layouts=len(set(ids)), angle=comparison(ids, a, b, draws),
                       increment_update=comparison(ids, no_increment[idx, k], b, draws),
                       endpoint_update=comparison(ids, no_endpoint[idx, k], b, draws),
                       p95_deg=float(np.percentile(b, 95)),
                       visual_update=comparison(ids, no_eye[idx, k], b, draws),
                       extreme_update=comparison(ids, no_extreme[idx, k], b, draws),
                       visual_shift_deg=float(abs(np.degrees(sensor)).mean()),
                       mean_correction_deg=float(abs(np.degrees(changes)).mean()),
                       improved=int((b < a).sum()), below_ten=int((b < 10.).sum()),
                       severe=int((b > spin.TAIL).sum()), expected=float(z['prob'][idx, k].sum()),
                       reversal=int(reversal[idx, k].sum()), switch=int(switches[idx, k].sum()) if k else None,
                       memory_risk=float(z['memory_risk'][idx, k].mean()),
                       memory_support=float(z['memory_support'][idx, k].mean()),
                       fixed=detection(event[idx, k], z['refresh_score'][idx, k], net['prior']['prior']['threshold']),
                       matched_volume=matched_volume(event[idx, k], z['refresh_score'][idx, k],
                                                     z['trigger_threshold'][idx, k]),
                       event=detection(event[idx, k], z['refresh_score'][idx, k],
                                       z['trigger_threshold'][idx, k]))
            if k == 0:
                out['servo'] = dict(frames=int(frames[idx, 0].sum()),
                                    extra_frames=int(frames[idx, 1].sum()),
                                    pushes_with_extra=int((frames[idx, 1] > 0).sum()))
            return out

        report.append(dict(all=stats(True), reversal=stats(reversal[:, k]), other=stats(~reversal[:, k]),
                           event=stats(event[:, k]), routine=stats(~event[:, k]),
                           complete=stats(horizons == 4),
                           cumulative_event=stats(event[:, :k+1].any(1)),
                           large_turn=stats(abs(turns[:, k]) > spin.TAIL),
                           by_scene={name: stats(scene == name) for name in robot.FAMILIES}))
    full = horizons == 4
    ids = inputs[full]
    starts = restarts.get('rows', [])
    if [r['index'] for r in starts] != list(ids):
        raise ValueError('Mismatched restart layouts')
    # Score only the original forecast until the first alarm. The recorded suffix
    # provides a new start exclusively after that alarm, at most once per layout.
    errors = np.array([r['forecasts_deg'] for r in starts])
    analysis = adaptive(cases, draws, ids, errors, z['refresh_score'][full, :3],
                        z['trigger_threshold'][full, :3])
    return report, analysis


def analyze(root, study, layouts, cache):
    verify_cases(study)
    paired = {}
    for mode in robot.TRIO:
        models = (dict(cache, reference=v148, prior=v148.load(robot.SPIN148))
                  if mode == 'v148' else cache)
        # The V172 arm issued V171 estimates. Use the reference side of the
        # comparison when checking these recorded live values.
        def check(study, mode, cases):
            if mode == 'v172':
                study = dict(cases=[dict(c, v148=c[mode]) for c in study['cases']])
                return compare_live(study, 'v148', cases)
            return compare_live(study, mode, cases)

        panel = replay.analyze(root, 'paired', mode, study, models, layouts, compare_live=check)
        panel['reference_model'] = 'v148' if mode == 'v148' else 'v171'
        panel['uncertainty_reference'] = reference_uncertainty(panel['cases'])
        compare(panel['all']['4'], panel['four_steps']['4'], 'Complete post-probe sequences')
        print(mode, panel['online_estimates'], 'verified issued estimates', flush=True)
        paired[mode] = panel
    return paired


def audit(root, publish=False):
    root = Path(root)
    rollout, review, image = [root/name for name in ('rollout.json', 'uncertainty.json', 'spin.png')]
    if publish and any(p.exists() for p in (rollout, review, image)):
        raise FileExistsError('Choose a new evaluation directory')
    study = read(root/'scores/paired.json')
    files = recordings(root)
    results = dict(weights=digest(robot.SPIN), v148=digest(robot.SPIN148), v171=digest(robot.SPIN171),
                   guide=digest(robot.v144.TERMINAL), bootstrap=BOOTSTRAP, seed=SEED)
    layouts = {}
    for name in robot.FAMILIES:
        folder = root/'paired'/name
        meta = read(folder/'manifest.json')
        if (meta['spin_sha256'] != results['weights'] or meta['spin148_sha256'] != results['v148']
                or meta['spin171_sha256'] != results['v171'] or meta['split'] != name
                or meta['block'] != 'paired'):
            raise ValueError('Wrong recording or checkpoint')
        layouts['paired', name] = _scan(folder/'scan.npz', meta['scan_sha256'])[2]
    cache = setup()
    try:
        paired = analyze(root, study, layouts, cache)
    finally:
        cache['engine'].close()
    full = paired['full']
    results.update(paired=paired, targets=rotation_targets(full['all']['4']))
    cases = full['cases']
    draws = indices(cases)
    restarts = refresh(cases, draws)
    report, adaptive_result = components(root, cases, draws, restarts)
    info = dict(paired_sha256=digest(root/'scores/paired.json'), files=files,
                components=report, adaptive=adaptive_result, refresh=restarts,
                refresh_reference=refresh_reference(cases, draws))
    compare(recordings(root), files, 'V176 forecasts')
    if publish:
        from .spin_figure import draw
        draw(results, info, image)
        save(rollout, results)
        save(review, info)
    else:
        compare(results, read(rollout), 'V176 forecasts')
        compare(info, read(review), 'V176 diagnostics')
    print('Four-step eligibility', results['targets'])
    print('Matched forecasts', full['reference']['all']['4'].get('rotation_deg'))
    print('Offline restarts', adaptive_result.get('restarts', 0), adaptive_result.get('open_vs_adaptive'))
    return results


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    audit(**vars(cli.parse_args()))
