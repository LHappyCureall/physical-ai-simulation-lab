"""Measure V66 open-loop yaw on consecutive commands actually issued in V68."""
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
from . import robot, rotation
from .score_protocol import DESIGN, TEST, verify_cases


def project(cache, layout, observed, reset, goal, commands, posterior, mu, mass, impulse, body):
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
    after, delta = rotation.apply(cache['rotation'], observed, u[0], path, mu, mass, impulse)
    return path, after, delta, solver


def errors(path, truth):
    """World yaw wraps at ±180 degrees. The SO(3) distance is quaternion-sign invariant."""
    y = np.degrees(abs(rotation.wrap(rotation.yaw(path)-rotation.yaw(truth))))
    diff = Rotation.from_quat(path[:, 3:7]).inv()*Rotation.from_quat(truth[:, 3:7])
    return np.stack([y, np.degrees(diff.magnitude())], axis=1)


def prefix(stored, actual):
    count = 0
    for a, b in zip(stored, actual):
        if not np.array_equal(a, b):
            break
        count += 1
    if not count:
        raise ValueError('The forecast must start with the executed command')
    return count


def trial(stem, layout, cache, expected):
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
            plan['hypotheses'], plan['estimated_friction'], plan['estimated_mass'], impulse, selected['body'])
        # Verify every shared prefix against the actual plan. A later divergence is
        # deliberate since the physical run replanned and can choose a new command.
        np.testing.assert_allclose(prior[:n], selected['unrotated'][:n], rtol=0., atol=1.e-6)
        logged = prior if mode == 'norotation' else after
        np.testing.assert_allclose(logged[:n], selected['path'][:n], rtol=0., atol=1.e-6)
        # The measured states and contact events enter only the error analysis.
        base = errors(prior[:, 0], truth[k+1:])
        corrected = errors(after[:, 0], truth[k+1:])
        onsets = [contact_count(contact[ticks[j]:ticks[j+1]]) for j in range(k, len(actions))]
        steps = [dict(horizon=j+1, onsets=sum(onsets[:j+1]),
                      contact_strokes=sum(v > 0 for v in onsets[:j+1]),
                      yaw_before_deg=float(x[0]), yaw_after_deg=float(y[0]),
                      rotation_before_deg=float(x[1]), rotation_after_deg=float(y[1]),
                      yaw_delta_rad=float(delta[j])) for j, (x, y) in enumerate(zip(base, corrected))]
        windows.append(dict(push=k+1, commanded_body=selected['body'], matching_prefix=n,
                            solver=solver, steps=steps))
    return windows


def summary(cases, draws, horizon, *, repeated=False, complete=False):
    """A layout is the sampling unit even when its windows overlap."""
    rows = [[w['steps'][horizon-1] for w in case['windows'] if len(w['steps']) >= horizon
             and (not complete or len(w['steps']) == 4)
             and (not repeated or w['steps'][horizon-1]['contact_strokes'] >= 2)] for case in cases]
    n = np.asarray(list(map(len, rows)))
    result = dict(windows=int(n.sum()), layouts=int((n > 0).sum()))
    if n.sum() == 0:
        return result
    den = n[draws].sum(axis=1)
    for label in ('yaw', 'rotation'):
        a, b = [np.array([sum(x[f'{label}_{key}_deg'] for x in row) for row in rows])
                for key in ('before', 'after')]
        values = (a-b)[draws].sum(axis=1)[den > 0]/den[den > 0]
        result[label+'_deg'] = dict(before=float(a.sum()/n.sum()), after=float(b.sum()/n.sum()),
                                      improvement=float((a-b).sum()/n.sum()), valid_draws=len(values),
                                      ci95=np.percentile(values, [2.5, 97.5]).tolist() if len(values) else None)
    return result


def analyze(root, block, mode, study, cache, layouts):
    cases = []
    for c in study['cases']:
        s, i = c['split'], c['case']
        stem = root/block/s/f'{mode}-{i:03d}'
        windows = trial(stem, layouts[block, s], cache, (s, i, mode))
        if len(windows) != sum(bool(t['queue_length']) for t in c[mode]['searches']):
            raise ValueError('Rollout coverage differs from physical scores')
        cases.append(dict(split=s, case=i, windows=windows))
    draws = indices(cases)
    result = {name: {str(h): summary(cases, draws, h, **kw) for h in range(1, 5)}
              for name, kw in [('all', {}), ('repeat_contact', dict(repeated=True)),
                               ('four_steps', dict(complete=True))]}
    records = [w for c in cases for w in c['windows']]
    result['solver'] = {key: sum(w['solver'][key] for w in records)
                        for key in ('ticks', 'fallback', 'unconverged')}
    result['matching_prefix'] = {str(h): sum(w['matching_prefix'] >= h for w in records)
                                 for h in range(1, 5)}
    result['cases'] = cases
    return result


def audit(root, publish=False):
    root = Path(root)
    dest = root/'rollout.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    hashes = read(root/'scores/sources.json')
    compare(sources(root), hashes, 'recordings')
    cache = planner.load_models(robot.TERMINAL)[2]
    cache['rotation'] = rotation.load()
    cache['engine'] = Verifier(V33_WEIGHTS, workers=1)
    layouts = {}
    data = dict(weights=digest(robot.ROTATION), bootstrap=BOOTSTRAP, seed=SEED)
    try:
        for block in TEST:
            study = read(root/'scores'/f'{block}.json')
            verify_cases(study, block)
            for s in DESIGN[block][0]:
                folder = root/block/s
                meta = read(folder/'manifest.json')
                if data['weights'] != meta['rotation_sha256']:
                    raise ValueError('Wrong angular checkpoint')
                layouts[block, s] = _scan(folder/'scan.npz', meta['scan_sha256'])[2]
            data[block] = {mode: analyze(root, block, mode, study, cache, layouts)
                           for mode in DESIGN[block][2] if mode != 'v46'}
    finally:
        cache['engine'].close()
    compare(sources(root), hashes, 'recordings after rollout')
    if publish:
        save(dest, data)
    else:
        compare(data, read(dest), 'rollout')
    for h, info in data['paired']['full']['all'].items():
        print(h, info)
    return data


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    audit(**vars(cli.parse_args()))
