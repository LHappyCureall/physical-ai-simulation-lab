"""Audit V34 measurements, causal proposal generation and shortlist decisions.

The CPU path checks the logged solver evidence and re-ranks all recorded
forecasts. --gpu also recomputes the shooting proposals and verified paths.
"""
from argparse import ArgumentParser
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from adjoint_lab.arm_score import _array
from coupled_lab import planner as search
from shooting_lab import arm_score as fast
from spatial_lab import arm_score as base
from .robot import MODES, SPLITS, V22_WEIGHTS, V23_WEIGHTS, V29_WEIGHTS, V32_WEIGHTS, arm_layout, robot


SHORTLIST = 6
COUNTS = ('ticks', 'newton', 'pcg', 'blocks', 'diagonal', 'fallback', 'unconverged')
FORECASTS = ('fast', 'raw', 'corrected')


def _evidence(review, horizon):
    fields = {'proposal', 'raw', 'solver', 'ids', 'bias_mm'}
    if not isinstance(review, dict) or set(review) != fields:
        raise ValueError('Missing or malformed review')
    count = len(review['proposal']['coupled']['queues'])
    ids = review['ids']
    if (len(ids) != SHORTLIST or len(set(ids)) != SHORTLIST
            or any(type(i) is not int or not 0 <= i < count for i in ids)):
        raise ValueError('Invalid proposal indices')
    raw = _array(review['raw'], (SHORTLIST, len(search.PROB), horizon, 3, 7))
    np.testing.assert_allclose(np.linalg.norm(raw[..., 3:], axis=-1), 1., atol=1.e-4)
    _array(review['bias_mm'], (3, 2))
    stats = review['solver']
    if (not isinstance(stats, dict) or set(stats) != set(COUNTS+('peak_residual',))
            or any(type(stats[k]) is not int or stats[k] < 0 for k in COUNTS)
            or stats['ticks'] != SHORTLIST*len(search.PROB)*horizon*60
            or stats['blocks']+stats['diagonal'] != stats['newton']
            or max(stats['fallback'], stats['unconverged']) > stats['ticks']
            or _array(stats['peak_residual'], ()) < 0.):
        raise ValueError('Inconsistent solver totals')
    return raw, stats


def _check_review(record, replay, recomputed=False):
    old, new = record.get('review'), replay.get('review')
    if old is None and new is None:
        return
    if old is None or new is None or old['ids'] != new['ids']:
        raise ValueError('Shortlist changed between capture and replay')
    trace = record['coupled']
    horizon = len(record['commands'])
    x, a = _evidence(old, horizon)
    y, b = _evidence(new, horizon)
    corrected = x.copy()
    corrected[..., :2] += np.asarray(old['bias_mm'])*.001
    np.testing.assert_allclose(trace['paths'], corrected, atol=1.e-10, rtol=0.)
    if any(a[k] != b[k] for k in COUNTS):
        raise ValueError('Replayed solver counts differ')
    np.testing.assert_allclose(a['peak_residual'], b['peak_residual'], rtol=1.e-4, atol=1.e-7)
    np.testing.assert_allclose(old['bias_mm'], new['bias_mm'], atol=.01 if recomputed else 1.e-7)
    if (base._pose_error(x, y) > [.2, .1]).any():
        raise ValueError('Uncorrected verifier pose disagrees with replay')
    proposal = old['proposal']
    if 'planning_ms' in proposal or 'review' in proposal:
        raise ValueError('Unexpected nested review or timer')
    # The outer controller timer covers the proposal and the verification together.
    if recomputed:
        fast._compare_full(proposal, new['proposal'])
    else:
        fast._check_plan(dict(proposal, planning_ms=record['planning_ms']), new['proposal'])
    queues = np.asarray(proposal['coupled']['queues'])[old['ids']]
    np.testing.assert_allclose(queues, trace['queues'], atol=1.e-8, rtol=0.)


def _check_plan(record, replay):
    fast._check_plan(record, replay)
    _check_review(record, replay)


def _decision(record, inputs, previous):
    observed, goal, remaining, models, inferred, mode, history = inputs
    review = record.get('review')
    if ('review' in record) != (mode != 'fast' and 'coupled' in record):
        raise ValueError('Review missing or unexpected for mode')
    source = record if review is None else review['proposal']
    prior = previous if previous and 'coupled' in previous else None
    proposal = fast._from_paths(source, observed, goal, remaining, models, inferred, 'full',
                                history, prior['commands'] if prior else None)
    if 'coupled' not in proposal:
        return proposal
    if proposal['shooting']['warm_start'] != (prior is not None):
        raise ValueError('Shooting warm start lacks an executed predecessor')
    fast._seeds(proposal, observed, goal, prior)
    if mode == 'fast':
        return proposal
    from . import planner
    raw, solver = _evidence(review, remaining)
    if mode == 'fixed' and solver['blocks']:
        raise ValueError('The fixed preconditioner must use only diagonal steps')
    return planner.rerank(proposal, observed, goal, history, inferred, mode, previous, raw, solver)


def _replay(*args, plans, gpu):
    previous = None

    def decide(*inputs):
        nonlocal previous
        record = plans[len(inputs[-1])]
        result = _decision(record, inputs, previous)
        if gpu:
            from . import planner
            # Replay the common first probe too, so the controller resets its cache.
            rerun = planner.plan(*inputs)
            fast._compare_full(record, rerun)
            _check_review(record, rerun, recomputed=True)
        previous = result
        return result

    return base._replay(*args, modes=MODES, planner=decide)


def _errors(prediction, start, measured, drift, peak):
    """Compare predicted and measured motions with their respective reset frames."""
    delta = 1000.*(prediction[1:, :2]-start[1:, :2])
    extent = float(np.linalg.norm(delta, axis=1).max())
    return dict(drift_mm=extent, drift_error_mm=extent-float(np.linalg.norm(drift, axis=1).max()),
                peak_error_mm=extent-peak, neighbor_xy_mm=float(np.linalg.norm(delta-drift, axis=1).mean()),
                target_xy_mm=float(1000.*np.linalg.norm(prediction[0, :2]-measured[0, :2])))


def _stroke(sensor, decision, z, k):
    fast._stroke(sensor, decision, z, k)
    if 'review' not in decision:
        return
    review = decision['review']
    trace = decision['coupled']
    proposal = review['proposal']['coupled']
    i = trace['selected']
    j = review['ids'][i]
    # Use the very same executed stroke for all three forecasts. The fast
    # controller's own first choice may be a different candidate.
    fast_pick = proposal['selected']
    np.testing.assert_allclose(decision['commands'], proposal['queues'][j], atol=1.e-8)
    measured = z['state'][z['ticks'][k+1], :, :7]
    drift = 1000.*(measured[1:, :2]-z['state'][0, 1:, :2])
    forecasts = {}
    for key, path in zip(FORECASTS, (proposal['paths'][j], review['raw'][i], trace['paths'][i])):
        forecasts[key] = _errors(np.asarray(path[0][0]), z['observed'][0], measured, drift, sensor['neighbor_peak_mm'])
    sensor['review'] = dict(
        solver=review['solver'], bias_mm=review['bias_mm'], forecasts=forecasts,
        changed_queue=j != fast_pick,
        changed_push=not base._match(decision['commands'][0], proposal['queues'][fast_pick][0]))


def _reviews(rows):
    result = dict(searches=len(rows), changed_queue=sum(r['changed_queue'] for r in rows),
                  changed_push=sum(r['changed_push'] for r in rows))
    if not rows:
        return result
    solver = {k: sum(r['solver'][k] for r in rows) for k in COUNTS}
    solver['peak_residual'] = max(r['solver']['peak_residual'] for r in rows)
    forecasts = {}
    for key in FORECASTS:
        values = [r['forecasts'][key] for r in rows]
        drift = np.array([v['drift_error_mm'] for v in values])
        forecasts[key] = dict(
            drift_mae_mm=float(np.mean(abs(drift))), drift_rmse_mm=float(np.sqrt(np.mean(drift**2))),
            drift_bias_mm=float(drift.mean()), peak_mae_mm=float(np.mean([abs(v['peak_error_mm']) for v in values])),
            neighbor_xy_mae_mm=float(np.mean([v['neighbor_xy_mm'] for v in values])),
            target_xy_mae_mm=float(np.mean([v['target_xy_mm'] for v in values])))
    result.update(solver=solver, forecasts=forecasts)
    return result


def _mode_summary(rows):
    result = fast._mode_summary(rows)
    seen, calls, first, warm = set(), [], [], []
    groups = {'1': [], '2': []}
    for row in rows:
        for s in row['sensors']:
            if 'coupled' not in s:
                continue
            h = str(s['coupled']['horizon'])
            key = row['source_split'], h
            (warm if key in seen else first).append(s)
            seen.add(key)
            calls.append(s)
            groups[h].append(s)
    for field, group in [('search_timing', calls), ('first_search_timing', first), ('warm_search_timing', warm)]:
        result[field]['max_ms'] = max((s['planning_ms'] for s in group), default=None)
    for h, group in groups.items():
        result['by_horizon'][h]['max_ms'] = max((s['planning_ms'] for s in group), default=None)
    result['review'] = _reviews([s['review'] for s in calls if 'review' in s])
    result['review_by_horizon'] = {h: _reviews([s['review'] for s in items if 'review' in s])
                                   for h, items in groups.items()}
    return result


def _trial(src, split, i, mode, *args, gpu=False):
    plans = base._load(src/f'{mode}-{i:03d}.json')['plans']

    def replay(*inputs):
        return _replay(*inputs, plans=plans, gpu=gpu)

    result, actions, errors = base._trial(src, split, i, mode, *args, replay=replay,
                                         check_plan=_check_plan, stroke=_stroke)
    result.update(planning_ms=[p['planning_ms'] for p in plans], screen=[], source_split=split,
                  max_endpoint_mm=max((s['neighbor_endpoint_mm'] for s in result['sensors']), default=0.),
                  peak_mm=max((s['neighbor_peak_mm'] for s in result['sensors']), default=0.))
    return result, actions, errors


def _summarize(split, digest, scan_sha, scan_stats, records, vision):
    result = base._summarize(split, digest, scan_sha, scan_stats, records, vision,
                             modes=MODES, summary=_mode_summary)
    limit = fast.v28.v26.LIMIT_MM
    result.update(deadline_ms=fast.DEADLINE_MS, limit_mm=limit, alpha=search.legacy.ALPHA, scenarios=len(search.PROB))
    for a, b in combinations(MODES, 2):
        x = np.array([r[a]['max_endpoint_mm'] for r in records])
        y = np.array([r[b]['max_endpoint_mm'] for r in records])
        delta = x-y
        rng = np.random.default_rng(base.SEED)
        ci = np.percentile(rng.choice(delta, (base.BOOTSTRAP, len(delta))).mean(1), [2.5, 97.5])
        result['paired'][f'{a}_vs_{b}'].update(
            drift_improvement_mm=float(delta.mean()), drift_ci95_mm=ci.tolist(),
            breaches_prevented=int(((x > limit) & (y <= limit)).sum()),
            breaches_added=int(((x <= limit) & (y > limit)).sum()))
    return result


def evaluate(src, weights_path, split, gpu=False):
    meta = base._load(Path(src)/'manifest.json')
    if meta['seed'] != SPLITS[split][0]:
        raise ValueError('Incorrect V34 reset seed')
    references = {k: hashlib.sha256(p.read_bytes()).hexdigest()
                  for k, p in (('v23_sha256', V23_WEIGHTS), ('v29_sha256', V29_WEIGHTS),
                               ('v32_sha256', V32_WEIGHTS))}
    if any(meta[k] != sha for k, sha in references.items()):
        raise ValueError('A prior checkpoint differs from the one used for capture')
    setup = {k: meta[k] for k in ('model_load_ms', 'warmup_ms', 'setup_ms')}
    if not isinstance(setup['setup_ms'], dict) or not setup['setup_ms']:
        raise ValueError('Missing CUDA graph preparation timings')
    for t in [setup['model_load_ms'], setup['warmup_ms'], *setup['setup_ms'].values()]:
        if type(t) not in (int, float) or t < 0 or not np.isfinite(t):
            raise ValueError('Invalid setup timing')
    ready = False

    def load(path):
        # CPU checks need the shared probe, posterior and saved quantile only.
        with np.load(V32_WEIGHTS, allow_pickle=False) as archive:
            q90 = float(_array(archive['_q90'], ()))
        if q90 < 0.:
            raise ValueError('Invalid conformal multiplier')
        if not gpu:
            return *search.load_models(V29_WEIGHTS), dict(q90=q90)
        from . import planner
        models = planner.load_models(path)
        np.testing.assert_allclose(models[2]['q90'], q90)
        return models

    def trial(folder, key, i, mode, initial, goal, models, K, T, inferred, props, manifest):
        nonlocal ready
        if gpu and not ready:
            from . import planner
            planner.warmup(models, inferred)
            ready = True
        return _trial(folder, key, i, mode, initial, goal, models, K, T, inferred, props, manifest, gpu=gpu)

    scores = base.evaluate(src, weights_path, split, modes=MODES, layout_source=robot, shapes=arm_layout,
                           baseline=V22_WEIGHTS, digest_key='v22_sha256', load_models=load,
                           trial=trial, summarize=_summarize)
    scores.update(**references, setup=setup)
    return scores


def combine(cohorts):
    """Pool independently checked splits. The verification backend does not alter scores."""
    keys = ('v23_sha256', 'v29_sha256', 'v32_sha256')
    if set(cohorts) != {'low', 'high'} or any(cohorts['low'][k] != cohorts['high'][k] for k in keys):
        raise ValueError('Expected both cohorts with identical archived weights')
    result = base._combine(cohorts, summarize=_summarize, digest_key='v22_sha256', splits=SPLITS)
    result.update({k: cohorts['low'][k] for k in keys})
    return result


def evaluate_both(root, weights_path, gpu=False):
    return combine({s: evaluate(Path(root)/s, weights_path, s, gpu=gpu) for s in ('low', 'high')})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('split', choices=(*SPLITS, 'both'))
    parser.add_argument('--gpu', action='store_true', help='Regenerate all searches and verifier forecasts')
    args = parser.parse_args()
    out = (evaluate_both(args.src, args.weights, args.gpu) if args.split == 'both'
           else evaluate(args.src, args.weights, args.split, args.gpu))
    print(json.dumps(out, indent=2, allow_nan=False))
