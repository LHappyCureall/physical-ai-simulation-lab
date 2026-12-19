"""A separate V32 guard experiment with new paired resets and frozen controllers."""
from argparse import ArgumentParser
import hashlib
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from spatial_lab.robot import robot as _layouts
from . import arm_score as primary
from .robot import SPLITS as ORIGINAL, V22_WEIGHTS, V23_WEIGHTS, V29_WEIGHTS, arm_layout


MODES = ('joint', 'full', 'guard')
SPLITS = {s: (seed, *ORIGINAL[s][1:]) for s, seed in [('low', 32071), ('high', 32072)]}
base = primary.base


def robot(split):
    return _layouts(split, splits=SPLITS)


def _references():
    return {key: hashlib.sha256(path.read_bytes()).hexdigest()
            for key, path in [('v23_sha256', V23_WEIGHTS), ('v29_sha256', V29_WEIGHTS)]}


def run(args):
    from . import guard, planner
    from .arm import FPS, LIMIT, PHASE, HZ, FLOOR, HEIGHT, PropertyBench, joint_names, episode, _save
    import os
    layouts = robot(args.split)[:args.count]
    if not layouts:
        raise ValueError('Empty set of Panda layouts')
    digests = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
               [('model_sha256', args.model), ('v22_sha256', V22_WEIGHTS), ('v23_sha256', V23_WEIGHTS),
                ('v29_sha256', V29_WEIGHTS)]}
    start = perf_counter()
    models = planner.load_models(args.model)
    loading_ms = (perf_counter()-start)*1000
    scan = np.zeros((3, 7))
    scan[:, 0] = [.385, .52, .655]
    scan[:, 2] = FLOOR+HEIGHT/2+.0001
    scan[:, 6] = 1.
    bench = PropertyBench(args.out, args.renders, scan, arm_layout(args.split), layouts[0][2], args.studio)
    scan_sha = bench.calibrate(scan)
    start = perf_counter()
    setup = planner.warmup(models, bench.inferred)
    warmup_ms = (perf_counter()-start)*1000
    print(f'[V32] model load {loading_ms:.2f} ms, warmup {warmup_ms:.2f} ms, {setup}', flush=True)

    def timed_plan(*inputs):
        # The controller synchronizes the selected CUDA stream before returning.
        begin = perf_counter()
        result = guard.plan(*inputs)
        result['planning_ms'] = (perf_counter()-begin)*1000
        return result

    recordings = []
    for i, (initial, goal, props) in enumerate(layouts):
        for mode in args.modes:
            recordings.append(episode(bench, args.out, args.split, i, mode, initial, goal, props,
                                      models, plan=timed_plan, studio='guard'))
    report = dict(
        isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
        split=args.split, seed=SPLITS[args.split][0], modes=args.modes, recordings=recordings, **digests,
        scan_sha256=scan_sha, scan_frame='Separated pieces, zero yaw, upright',
        model_load_ms=loading_ms, warmup_ms=warmup_ms, setup_ms=setup,
        timing='Planner wall time per decision in ms, including synchronization, excluding sensing and control',
        base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
        base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist(),
        feedback='After each stroke, RGB-D poses and a scalar hand impulse summed over the stroke',
        hz=HZ, renders=args.renders, studio_fps=FPS if args.studio else None,
        phases=PHASE, joints=joint_names, stroke_budget=LIMIT,
        state='World XYZ, XYZW quaternion, linear XYZ m/s and angular XYZ rad/s',
        actions='Pusher XY start, XY end (world metres), duration (seconds)',
        depth='Camera-axis distance in metres, T maps camera to world',
        impulses='Magnitudes of pair and hand normal impulses (N s), t advances state t to t+1')
    _save(args.out/'manifest.json', report)


def _decision(record, inputs, previous):
    """Rebuild Full from the same camera history, then re-score its queues for Guard."""
    observed, goal, remaining, models, layout, mode, history = inputs
    policy = 'full' if mode == 'guard' else mode
    original = record
    if mode == 'guard' and 'coupled' in record:
        c, d = record['coupled'], record['shooting']
        cost = np.asarray(c['joint_m'])+.00035*np.asarray(d['radius_mm'])
        # The main audit checks the unpenalized objective. Substitute its gain
        # temporarily, then independently check Guard's recorded gain below.
        detail = dict(d, gain_mm=float(1000.*(cost[d['initial_index']]-cost.min())))
        original = dict(record, shooting=detail)
    result = primary._from_paths(original, observed, goal, remaining, models, layout, policy, history,
                                 previous['commands'] if previous else None)
    if mode != 'guard' or 'coupled' not in result:
        return result

    from .guard import penalty
    trace, detail = result['coupled'], record['shooting']
    paths = np.asarray(trace['paths'])
    barrier = penalty(paths, history[0][0], layout)
    objective = np.asarray(trace['objective_m'])+barrier
    pick = int(objective.argmin())
    gain = 1000.*(objective[detail['initial_index']]-objective[pick])
    np.testing.assert_allclose(primary.v30._array(detail['gain_mm'], ()), gain, atol=1.e-6)
    delta = paths[pick, :, 0, 0, :2]-paths[pick, 0, 0, 0, :2]
    sigma = np.sqrt(np.sum(delta**2, axis=-1) @ primary.search.PROB)
    trace.update(selected=pick, selected_paths=paths[pick].tolist(), objective_m=objective.tolist(),
                 barrier_m=barrier.tolist())
    result.update(shooting=detail, cost_m=float(objective[pick]), commands=trace['queues'][pick],
                  predicted=paths[pick, 0].tolist(), sigma_mm=float(1000.*sigma))
    return result


def _replay(*args, plans, gpu):
    previous = None

    def decide(*inputs):
        nonlocal previous
        observed, goal, _, _, _, _, history = inputs
        record = plans[len(history)]
        result = _decision(record, inputs, previous)
        if 'shooting' in result:
            if result['shooting']['warm_start'] != (previous is not None):
                raise ValueError('Warm start and previous decision disagree')
            primary._seeds(result, observed, goal, previous)
        if gpu:
            from . import guard
            primary._compare_full(record, guard.plan(*inputs))
        previous = result if 'coupled' in result else None
        return result

    return base._replay(*args, modes=MODES, planner=decide)


def _stroke(sensor, decision, z, k):
    primary._stroke(sensor, decision, z, k)
    a = decision.get('coupled', {})
    if 'barrier_m' in a:
        plain = int(np.argmin(np.asarray(a['joint_m'])+.00035*np.asarray(decision['shooting']['radius_mm'])))
        i = a['selected']
        sensor['guard'] = dict(
            changed_vs_full=plain != i, changed_push_vs_full=not base._match(a['queues'][plain][0],
                                                                            decision['commands'][0]),
            barrier_mm=1000.*a['barrier_m'][i], full_barrier_mm=1000.*a['barrier_m'][plain])


def _mode_summary(rows):
    result = primary._mode_summary(rows)
    changes = [s['guard'] for r in rows for s in r['sensors'] if 'guard' in s]
    if changes:
        result['guard'] = dict(searches=len(changes),
                               changed_vs_full=sum(c['changed_vs_full'] for c in changes),
                               changed_push_vs_full=sum(c['changed_push_vs_full'] for c in changes),
                               mean_barrier_mm=float(np.mean([c['barrier_mm'] for c in changes])),
                               full_barrier_mm=float(np.mean([c['full_barrier_mm'] for c in changes])))
    return result


def _trial(src, split, i, mode, *args, gpu=False):
    plans = base._load(src/f'{mode}-{i:03d}.json')['plans']

    def replay(*inputs):
        return _replay(*inputs, plans=plans, gpu=gpu)

    result, actions, errors = base._trial(src, split, i, mode, *args, replay=replay,
                                         check_plan=primary._check_plan, stroke=_stroke)
    result.update(planning_ms=[p['planning_ms'] for p in plans], screen=[], source_split=split,
                  max_endpoint_mm=max((s['neighbor_endpoint_mm'] for s in result['sensors']), default=0.),
                  peak_mm=max((s['neighbor_peak_mm'] for s in result['sensors']), default=0.))
    return result, actions, errors


def _summarize(split, digest, scan_sha, scan_stats, records, vision):
    result = base._summarize(split, digest, scan_sha, scan_stats, records, vision,
                             modes=MODES, summary=_mode_summary)
    limit = primary.v28.v26.LIMIT_MM
    result.update(deadline_ms=primary.DEADLINE_MS, limit_mm=limit, alpha=primary.search.legacy.ALPHA,
                  scenarios=len(primary.search.PROB))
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
    from . import planner
    references = _references()
    if meta['seed'] != SPLITS[split][0]:
        raise ValueError('Unexpected follow-up seed')
    if any(meta[k] != sha for k, sha in references.items()):
        raise ValueError('A prior checkpoint differs from the one used for capture')
    setup = {k: meta[k] for k in ('model_load_ms', 'warmup_ms', 'setup_ms')}
    if not isinstance(setup['setup_ms'], dict) or not setup['setup_ms']:
        raise ValueError('Missing CUDA graph preparation timings')
    for t in [setup['model_load_ms'], setup['warmup_ms'], *setup['setup_ms'].values()]:
        if type(t) not in (int, float) or t < 0 or not np.isfinite(t):
            raise ValueError('Invalid setup timing')
    ready = False

    def trial(folder, key, i, mode, initial, goal, models, K, T, inferred, props, manifest):
        nonlocal ready
        if gpu and not ready:
            planner.warmup(models, inferred)
            ready = True
        return _trial(folder, key, i, mode, initial, goal, models, K, T, inferred, props, manifest, gpu=gpu)

    scores = base.evaluate(src, weights_path, split, modes=MODES, layout_source=robot, shapes=arm_layout,
                           baseline=V22_WEIGHTS, digest_key='v22_sha256', load_models=planner.load_models,
                           trial=trial, summarize=_summarize)
    scores.update(**references, setup=setup)
    return scores


def combine(cohorts):
    """Pool independently checked splits. The verification backend does not alter scores."""
    keys = ('v23_sha256', 'v29_sha256')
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
    parser.add_argument('--gpu', action='store_true', help='Regenerate all searches, including shooting iterations, on CUDA')
    args = parser.parse_args()
    out = (evaluate_both(args.src, args.weights, args.gpu) if args.split == 'both'
           else evaluate(args.src, args.weights, args.split, args.gpu))
    print(json.dumps(out, indent=2, allow_nan=False))
