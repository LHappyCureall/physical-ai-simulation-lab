"""Audit the held-out V26 geometry intervention, including rejected strokes and stops."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from spatial_lab import arm_score as base
from . import arm_score as original, guard
from .guard_robot import MODES, SPLITS, V22_WEIGHTS, arm_layout, robot


def _check_plan(record, replay):
    original._check_plan(record, replay)
    a, b = record.get('screen'), replay.get('screen')
    if a is None and b is None:
        return
    if not isinstance(a, dict) or not isinstance(b, dict) or a.keys() != b.keys():
        raise ValueError('Missing geometry screen')
    if (type(a['selected']) is not int or a['selected'] != b['selected']
            or any(type(x) is not bool for x in a['accepted']) or a['accepted'] != b['accepted']):
        raise ValueError('Invalid intervention decision')
    for key in ('commands', 'drift_m', 'projected_m', 'gap_m', 'progress_m'):
        x, y = np.asarray(a[key], float), np.asarray(b[key], float)
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f'Invalid screening field {key}')
        np.testing.assert_allclose(x, y, rtol=1.e-4, atol=1.e-5)
    # Recompute the threshold test on the stored measurements, including rejected options.
    valid = []
    for gaps, projected, progress in zip(a['gap_m'], a['projected_m'], a['progress_m']):
        valid.append(progress > .002 and all(
            guard.LIMIT-drift >= .004 and pred <= guard.LIMIT-.004
            and gap >= .006-.30*(guard.LIMIT-drift)
            for drift, gap, pred in zip(a['drift_m'], gaps, projected)))
    selected = valid.index(True) if any(valid) else -1
    if valid != a['accepted'] or a['selected'] != selected:
        raise ValueError('Expected the first admissible stroke prefix')
    if selected < 0:
        if record['commands'] or record.get('reason') != 'no admissible stroke prefix':
            raise ValueError('An infeasible intervention must stop')
    else:
        np.testing.assert_allclose(record['commands'], [a['commands'][selected]], atol=1.e-10)


def _replay(*args):
    return base._replay(*args, modes=MODES, planner=guard.plan)


def _screen_info(screen):
    i = screen['selected']
    commands = np.asarray(screen['commands'])
    length = 1000*np.linalg.norm(commands[:, :2]-commands[:, 2:4], axis=-1)
    return dict(choice='stop' if i < 0 else 'nominal' if i == 0 else 'shortened',
                candidates=len(length), nominal_mm=float(length[0]),
                chosen_mm=float(length[i]) if i >= 0 else None,
                clearance_mm=float(1000*min(screen['gap_m'][i])) if i >= 0 else None,
                observed_before_mm=float(1000*max(screen['drift_m'])))


def _trial(src, split, i, mode, *args):
    result, actions, errors = base._trial(src, split, i, mode, *args, replay=_replay,
                                         check_plan=_check_plan, stroke=original._stroke)
    sensors = result['sensors']
    result['max_endpoint_mm'] = max((s['neighbor_endpoint_mm'] for s in sensors), default=0.)
    result['peak_mm'] = max((s['neighbor_peak_mm'] for s in sensors), default=0.)
    # Stopped decisions have no sensor row. Include them in the intervention denominator.
    plans = base._load(src/f'{mode}-{i:03d}.json')['plans']
    result['screen'] = [dict(push=k+1, **_screen_info(p['screen']))
                        for k, p in enumerate(plans) if 'screen' in p]
    return result, actions, errors


def _mode_summary(rows):
    result = original._mode_summary(rows)
    screens = [d for row in rows for d in row['screen']]
    cuts = [d['nominal_mm']-d['chosen_mm'] for d in screens if d['choice'] == 'shortened']
    result['screen'] = dict(
        decisions=len(screens), nominal=sum(d['choice'] == 'nominal' for d in screens),
        shortened=len(cuts), stopped=sum(d['choice'] == 'stop' for d in screens),
        mean_shortening_mm=float(np.mean(cuts)) if cuts else None)
    result['completed_three'] = sum(r['strokes'] == base.BUDGET for r in rows)
    result['mean_progress_mm'] = float(np.mean([r['distance_mm'][0]-r['final_mm'] for r in rows]))
    return result


def _summarize(split, digest, scan_sha, scan_stats, records, vision):
    result = base._summarize(split, digest, scan_sha, scan_stats, records, vision,
                             modes=MODES, summary=_mode_summary)
    result['limit_mm'] = original.LIMIT_MM
    for a, b in combinations(MODES, 2):
        x = np.array([r[a]['max_endpoint_mm'] for r in records])
        y = np.array([r[b]['max_endpoint_mm'] for r in records])
        limit = original.LIMIT_MM
        delta = x-y
        rng = np.random.default_rng(base.SEED)
        ci = np.percentile(rng.choice(delta, (base.BOOTSTRAP, len(delta))).mean(1), [2.5, 97.5])
        result['paired'][f'{a}_vs_{b}'].update(
            drift_improvement_mm=float(delta.mean()), drift_ci95_mm=ci.tolist(),
            breaches_prevented=int(((x > limit) & (y <= limit)).sum()),
            breaches_added=int(((x <= limit) & (y > limit)).sum()))
    return result


def evaluate(src, weights_path, split):
    return base.evaluate(src, weights_path, split, modes=MODES, layout_source=robot, shapes=arm_layout,
                         baseline=V22_WEIGHTS, digest_key='v22_sha256', load_models=guard.load_models,
                         trial=_trial, summarize=_summarize)


def evaluate_both(root, weights_path):
    cohorts = {s: evaluate(Path(root)/s, weights_path, s) for s in ('low', 'high')}
    return base._combine(cohorts, summarize=_summarize, digest_key='v22_sha256', splits=SPLITS)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('split', choices=(*SPLITS, 'both'))
    args = parser.parse_args()
    out = (evaluate_both(args.src, args.weights) if args.split == 'both'
           else evaluate(args.src, args.weights, args.split))
    print(json.dumps(out, indent=2, allow_nan=False))
