"""Post-hoc reachability check at the last push. No policy fitting or physical executions."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from coupled_lab import planner as beam
from fidelity_lab.native import Verifier
from horizon_lab.planner import LIMIT
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from reach_lab import contact, residual
from reach_lab.robot import V33_WEIGHTS
from refine_lab import correct
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from . import planner
from .robot import BUDGET, protocol


def rays(state, goal, layout):
    """19 directions × 11 offsets × 5 lengths before screening."""
    geom = contact.frame(state, layout)
    xy = state[0, :2]
    delta = goal-xy
    u, side, shift = [v.ravel() for v in np.meshgrid(
        np.deg2rad(np.arange(-72., 73., 8.)), np.linspace(-.035, .035, 11),
        [-.014, -.007, 0., .007, .014], indexing='ij')]
    q, ok = contact.rays(geom, xy, np.arctan2(delta[1], delta[0])+u, side,
                         np.linalg.norm(delta)*np.cos(u)+shift)
    return np.unique(q[ok], axis=0)


def summarize(cmd, miss, peaks):
    """A central target hit requires a drift-feasible queue under all five hypotheses."""
    if len(cmd) != len(miss) or miss.shape != (len(cmd), 5) or miss.shape != peaks.shape:
        raise ValueError('Mismatched lanes')
    if not (np.isfinite(miss).all() and np.isfinite(peaks).all()):
        raise ValueError('Nonfinite trajectory')
    safe = np.max(peaks, axis=1) <= LIMIT
    hit = (miss[:, 0] <= .010) & safe
    robust = (np.max(miss, axis=1) <= .010) & safe
    best = None
    if safe.any():
        j = int(np.where(safe, miss[:, 0], np.inf).argmin())
        best = dict(command=cmd[j].tolist(), miss_mm=(miss[j]*1000).tolist(),
                    peak_mm=(peaks[j]*1000).tolist())
    return dict(screened=len(cmd), feasible=int(safe.sum()), central=int(hit.sum()),
                all_five=int(robust.sum()), best=best)


def evaluate(src, scan, plans, models):
    """Re-register only the five rest frames before the fifth push."""
    with np.load(src, allow_pickle=False) as z:
        rgb, depth = z['rgb'], z['depth']
        poses = [estimate(rgb[i], depth[i], *scan, tabletop=True) for i in range(BUDGET)]
        goal, ticks, paddle = z['goal'], z['ticks'], z['paddle']
    layout = scan[2]
    valid = []
    for k in range(BUDGET-1):
        if k and plans[k]['horizon']['body']:
            continue
        impulse = float(paddle[ticks[k]:ticks[k+1]].sum(dtype=np.float64))
        valid.append((poses[k], np.array(plans[k]['commands'][0]), poses[k+1], impulse))
    z, posterior = beam.update(valid, layout, models[0][0][0])
    np.testing.assert_allclose(posterior, plans[BUDGET-1]['hypotheses'], atol=1.e-8, rtol=0.)
    lanes = beam._points(z, posterior)
    state, origin = poses[-1], poses[0]
    cache = models[2]
    cmd = rays(state, goal, layout)
    errors, drifts = np.empty((len(cmd), 5)), np.empty((len(cmd), 5))
    for i in range(0, len(cmd), 64):
        j = slice(i, i+64)
        commands = cmd[j, None]
        raw, _, peaks = cache['engine'].predict(state, commands, layout, lanes, reset_xy=origin[:, :2])
        pred = residual.correct(cache['residual'], state, origin, goal, commands, raw, extended=True)
        pred = correct.apply(cache['uniform'], state, origin, goal, commands, pred, layout)
        errors[j] = np.linalg.norm(pred[:, :, 0, 0, :2]-goal, axis=2)
        end = np.linalg.norm(pred[:, :, 0, 1:, :2]-origin[1:, :2], axis=-1).max(2)
        drifts[j] = np.maximum(peaks[:, :, 0], end)
    return summarize(cmd, errors, drifts)


def study(root, workers):
    models = planner.load_models()
    engine = models[2]['engine'] = Verifier(V33_WEIGHTS, workers=workers)
    entries = []
    hashes = {}
    try:
        for split in ('low', 'high'):
            src = root/'paired'/split
            scan = _scan(src/'scan.npz', digest(src/'scan.npz'))
            for i in range(len(protocol('paired')[2](split))):
                stem = src/f'full-{i:03d}'
                episode = stem.with_suffix('.npz')
                logfile = stem.with_suffix('.json')
                for file in (episode, logfile, src/'scan.npz'):
                    hashes[file.relative_to(root).as_posix()] = digest(file)
                with np.load(episode, allow_pickle=False) as z:
                    if len(z['actions']) != BUDGET:
                        continue
                    xy, z_goal = z['state'][:, :, :2].astype(float), z['goal']
                    if (np.linalg.norm(xy[-1, 0]-z['goal']) <= .010 or
                            np.linalg.norm(xy[:, 1:]-xy[:1, 1:], axis=-1).max() > LIMIT):
                        continue
                plans = read(logfile)['plans']
                finals = plans[-1]['horizon']['finalists']
                best = min(1000*np.linalg.norm(np.array(r['path'][0][0][:2])-z_goal)
                           for r in finals if r['feasible'])
                if best <= 10.:
                    continue
                result = evaluate(episode, scan, plans, models)
                entries.append(dict(split=split, case=i, online_best_mm=float(best), **result))
        return dict(cases=entries, eligible=len(entries), central=sum(r['central']>0 for r in entries),
                    all_five=sum(r['all_five']>0 for r in entries), sources=hashes)
    finally:
        engine.close()


def audit(root, workers, publish=False):
    dst = root/'scores/terminal.json'
    if publish and dst.exists():
        raise FileExistsError(dst)
    result = study(root, workers)
    paired = read(root/'scores/paired.json')
    sources = read(root/'scores/sources.json')
    if any(sources[path] != value for path, value in result['sources'].items()):
        raise ValueError('Inconsistent capture hashes')
    expected = [(c['split'], c['case']) for c in paired['cases'] if c['full']['goal_only']
                and c['full']['last_chance'] and c['full']['last_chance']['best_reviewed_mm'] > 10.]
    if [(r['split'], r['case']) for r in result['cases']] != expected:
        raise ValueError('Inconsistent terminal study population')
    if publish:
        save(dst, result)
    else:
        compare(result, read(dst), 'V46 terminal diagnostic')
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    out = audit(args.root, args.workers, args.publish)
    print({k:out[k] for k in ('eligible','central','all_five')})
