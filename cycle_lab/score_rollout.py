"""Measure V72 open-loop target orientation and XY error on issued commands."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from continual_lab import response
from continual_lab.planner import trajectory
from continual_lab.score_events import contact_count
from coupled_lab import planner as material
from fidelity_lab.native import Verifier
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import compare, read
from reach_lab import residual
from reach_lab.robot import V33_WEIGHTS
from refine_lab import correct
from refine_lab.score import sources
from refine_lab.score_metrics import indices
from terminal_lab import planner
from unified_lab.arm_score import _scan
from fork_lab.score_rollout import errors, prefix
from . import robot
from .score_protocol import DESIGN, TEST, orientation_targets, verify_cases


def project(cache, layout, observed, reset, goal, commands, posterior, mu, mass, impulse, body, *,
            correction=None):
    """One nominal lane. All observations and material estimates predate the first command."""
    points = material._points(np.zeros((1, 3, 8)), np.asarray(posterior))[:1]
    u = np.asarray(commands, float)[None]
    raw, solver, _ = cache['engine'].predict(observed, u, layout, points, reset_xy=reset[:, :2])
    path = residual.correct(cache['residual'], observed, reset, goal, u, raw, extended=True)
    path = correct.apply(cache['uniform'], observed, reset, goal, u, path, layout)[0, 0]
    if body == 0:
        x, basis = response.features(observed, u[0, :1], path[:1], mu, mass, impulse)
        _, change = response.predict(cache['continual'], x, basis, 'full')
        path = trajectory(path, change[0])
    if correction is None:
        from . import world
        after, delta = world.apply(cache['world'], observed, u[0], path, mu, mass, impulse)
    else:
        after, delta = correction(cache['world'], observed, u[0], path, mu, mass, impulse, layout)
    return path, after, delta, solver


def level_target(path):
    """Keep every uncorrected target heading but assume a level table, with no fitting."""
    q = np.array(path, dtype=float, copy=True)
    x, y, z, w = q[:, 3:7].T
    heading = np.arctan2(2*(x*y+z*w), 1.-2*(y*y+z*z))
    q[:, 3:7] = Rotation.from_euler('z', heading).as_quat()
    return q


def trial(stem, layout, cache, expected, *, correction=None, reference=None):
    log = read(stem.with_suffix('.json'))
    mode = log['mode']
    if (log['split'], log['case'], mode) != expected:
        raise ValueError('Unexpected rollout identity')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
        ticks, paddle, contact = z['ticks'], z['paddle'], z['contact']
        actions, observed, goal = z['actions'], z['observed'], z['goal']
        truth = z['state'][ticks, 0, :7].astype(float)
    windows = []
    for k in range(1, len(actions)):
        plan = log['plans'][k]
        h = plan['horizon']
        selected = h['finalists'][h['selected']]
        u = actions[k:]
        n = prefix(selected['commands'], u)
        impulse = float(paddle[ticks[k-1]:ticks[k]].sum(dtype=float))
        prior, after, delta, solver = project(cache, layout, observed[k], observed[0], goal, u,
            plan['hypotheses'], plan['estimated_friction'], plan['estimated_mass'], impulse, selected['body'],
            correction=correction)
        # Verify every shared prefix against the actual plan. A later divergence is
        # deliberate since the physical run replanned and can choose a new command.
        np.testing.assert_allclose(prior[:n], selected['unrotated'][:n], rtol=0., atol=1.e-6)
        logged = prior if mode == 'noworld' else after
        np.testing.assert_allclose(logged[:n], selected['path'][:n], rtol=0., atol=1.e-6)
        expected_delta = np.zeros(n) if mode == 'noworld' else delta[:n]
        np.testing.assert_allclose(expected_delta, selected['yaw_delta'][:n], rtol=0., atol=1.e-6)
        if reference is not None:
            frozen = reference(cache['world'], observed[k], u, prior, plan['estimated_friction'],
                               plan['estimated_mass'], impulse, layout)
        # The measured states and contact events enter only the error analysis.
        base = errors(prior[:, 0], truth[k+1:])
        corrected = errors(after[:, 0], truth[k+1:])
        level = errors(level_target(prior[:, 0]), truth[k+1:])[:, 1]
        planar = [1000.*np.linalg.norm(path[:, 0, :2]-truth[k+1:, :2], axis=1) for path in (prior, after)]
        onsets = [contact_count(contact[ticks[j]:ticks[j+1]]) for j in range(k, len(actions))]
        steps = [dict(horizon=j+1, onsets=sum(onsets[:j+1]),
                      contact_strokes=sum(v > 0 for v in onsets[:j+1]),
                      yaw_before_deg=float(x[0]), yaw_after_deg=float(y[0]),
                      rotation_before_deg=float(x[1]), rotation_after_deg=float(y[1]),
                      xy_before_mm=float(planar[0][j]), xy_after_mm=float(planar[1][j]),
                      level_deg=float(level[j]), yaw_delta_rad=float(delta[j]))
                 for j, (x, y) in enumerate(zip(base, corrected))]
        if reference is not None:
            old = errors(frozen[:, 0], truth[k+1:])
            xy = 1000.*np.linalg.norm(frozen[:, 0, :2]-truth[k+1:, :2], axis=1)
            for step, (a, b), d in zip(steps, old, xy, strict=True):
                step.update(yaw_reference_deg=float(a), rotation_reference_deg=float(b),
                            xy_reference_mm=float(d))
        windows.append(dict(push=k+1, commanded_body=selected['body'], matching_prefix=n,
                            solver=solver, steps=steps))
    return windows


def summary(cases, draws, horizon, *, repeated=False, complete=False, baseline='before'):
    """A layout is the sampling unit even when its windows overlap."""
    rows = [[w['steps'][horizon-1] for w in case['windows'] if len(w['steps']) >= horizon
             and (not complete or len(w['steps']) == 4)
             and (not repeated or w['steps'][horizon-1]['contact_strokes'] >= 2)] for case in cases]
    n = np.asarray(list(map(len, rows)))
    result = dict(windows=int(n.sum()), layouts=int((n > 0).sum()))
    if n.sum() == 0:
        return result
    den = n[draws].sum(axis=1)
    valid = den > 0
    for label, unit in [('yaw', 'deg'), ('rotation', 'deg'), ('xy', 'mm')]:
        before, after = [np.array([sum(x[f'{label}_{key}_{unit}'] for x in row) for row in rows])
                         for key in (baseline, 'after')]
        first, second = [v[draws].sum(axis=1)[valid]/den[valid] for v in (before, after)]
        values = np.array([x[f'{label}_after_{unit}'] for row in rows for x in row])

        def interval(sample):
            return np.percentile(sample, [2.5, 97.5]).tolist() if len(sample) else None

        info = dict(before=float(before.sum()/n.sum()), after=float(after.sum()/n.sum()),
                    median_after=float(np.median(values)), p95_after=float(np.percentile(values, 95)),
                    improvement=float((before-after).sum()/n.sum()), valid_draws=len(first),
                    ci95=interval(first-second), after_ci95=interval(second), before_ci95=interval(first))
        if label == 'rotation':
            level = np.array([sum(x['level_deg'] for x in row) for row in rows])
            level_draws = level[draws].sum(axis=1)[valid]/den[valid]
            info.update(below_10_deg=int((values < 10.).sum()), at_least_90_deg=int((values >= 90.).sum()),
                        level_deg=float(level.sum()/n.sum()), level_improvement=float((level-after).sum()/n.sum()),
                        level_ci95=interval(level_draws-second))
        result[label+'_'+unit] = info
    return result


def analyze(root, block, mode, study, cache, layouts, *, correction=None, reference=None):
    cases = []
    for c in study['cases']:
        s, i = c['split'], c['case']
        stem = root/block/s/f'{mode}-{i:03d}'
        windows = trial(stem, layouts[block, s], cache, (s, i, mode), correction=correction,
                        reference=reference)
        if len(windows) != sum(bool(t['queue_length']) for t in c[mode]['searches']):
            raise ValueError('Rollout coverage differs from physical scores')
        cases.append(dict(split=s, case=i, windows=windows))
    draws = indices(cases)
    def comparisons(baseline):
        return {name: {str(h): summary(cases, draws, h, baseline=baseline, **kw) for h in range(1, 5)}
                for name, kw in [('all', {}), ('repeat_contact', dict(repeated=True)),
                                 ('four_steps', dict(complete=True))]}
    result = comparisons('before')
    if reference is not None:
        result['reference'] = comparisons('reference')
    records = [w for c in cases for w in c['windows']]
    result['solver'] = {key: sum(w['solver'][key] for w in records)
                        for key in ('ticks', 'fallback', 'unconverged')}
    result['matching_prefix'] = {str(h): sum(w['matching_prefix'] >= h for w in records)
                                 for h in range(1, 5)}
    result['cases'] = cases
    return result


def audit(root, publish=False, *, bench=robot, design=DESIGN, verify=verify_cases, model=None,
          reference=None):
    correction = None if model is None else model.apply
    if model is None:
        from . import world as model
    root = Path(root)
    dest = root/'rollout.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    hashes = read(root/'scores/sources.json')
    compare(sources(root), hashes, 'recordings')
    cache = planner.load_models(bench.TERMINAL)[2]
    cache['world'] = model.load(bench.WORLD)
    cache['engine'] = Verifier(V33_WEIGHTS, workers=1)
    layouts = {}
    data = dict(weights=digest(bench.WORLD), bootstrap=BOOTSTRAP, seed=SEED)
    try:
        for block in TEST:
            study = read(root/'scores'/f'{block}.json')
            verify(study, block)
            for s in design[block][0]:
                folder = root/block/s
                meta = read(folder/'manifest.json')
                if data['weights'] != meta['world_sha256']:
                    raise ValueError('Wrong world-model checkpoint')
                layouts[block, s] = _scan(folder/'scan.npz', meta['scan_sha256'])[2]
            data[block] = {mode: analyze(root, block, mode, study, cache, layouts, correction=correction,
                                         reference=reference if block == 'paired' else None)
                           for mode in design[block][2] if mode != 'v46'}
    finally:
        cache['engine'].close()
    primary = data['paired']['full']
    compare(primary['all']['4'], primary['four_steps']['4'], 'four-step population')
    data['targets'] = orientation_targets(primary['all']['4'])
    compare(sources(root), hashes, 'recordings after rollout')
    if publish:
        save(dest, data)
    else:
        compare(data, read(dest), 'rollout')
    for h, info in data['paired']['full']['all'].items():
        print(h, info.get('windows'), info.get('rotation_deg'), info.get('yaw_deg'))
    print(data['targets'])
    return data


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    audit(**vars(cli.parse_args()))
