"""Audit the V72 controller and the latency of every planner call on matched layouts."""
from argparse import ArgumentParser
from functools import partial as bind
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from budget_lab import score_metrics as metrics
from clearance_lab import score as prior
from continual_lab import robot as v51
from fork_lab import score as previous
from passage_lab import score as common, servo
from return_lab import score as checkpoints
from return_lab.diagnose import classify
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import read
from reach_lab import contact
from refine_lab.score_metrics import indices, timing
from unified_lab.arm_score import _scan, _scan_errors
from . import library, robot
from .score_protocol import (CALLS, DESIGN, FAMILIES, TEST, call_types, impulse_review,
                             targets, verify_cases, verify_schedule)


def yaw(path):
    x, y, z, w = np.asarray(path)[:, 0, 3:].T
    return np.arctan2(2*(x*y+z*w), 1-2*(y*y+z*z))


def world_fee(f, goal):
    """Recompute the V72 fee in metres from both predicted endpoints."""
    def value(path):
        d = np.linalg.norm(np.array(path[-1][0][:2])-goal)
        return .66*d-np.clip(.012-d, 0., .005)
    return float(np.clip(value(f['path'])-value(f['unrotated']), -.025, .025))


def original(f, mode):
    """Recover the earlier pose and cost only after verifying the V72 update."""
    n = len(f['commands'])
    before = np.asarray(f['unrotated'], float)
    after = np.asarray(f['path'], float)
    delta = np.asarray(f['yaw_delta'], float)
    if (n == 0 or delta.shape != (n,) or before.shape != (n, 3, 7) or before.shape != after.shape
            or not all(np.isfinite(x).all() for x in (before, after, delta))):
        raise ValueError('Invalid world-model pose record')
    for path in (before, after):
        np.testing.assert_allclose(np.linalg.norm(path[..., 3:], axis=-1), 1., rtol=0., atol=2.e-5)
    np.testing.assert_allclose(before[:, 1:], after[:, 1:], rtol=0., atol=1.e-8)
    np.testing.assert_allclose(before[:, 0, 2], after[:, 0, 2], rtol=0., atol=1.e-8)
    diff = yaw(after)-yaw(before)
    np.testing.assert_allclose(np.arctan2(np.sin(diff), np.cos(diff)), delta, rtol=0., atol=1.e-6)
    shift = after[:, 0, :2]-before[:, 0, :2]
    step = np.diff(shift, axis=0, prepend=np.zeros((1, 2)))
    if (abs(step).max() > .01000001 or abs(shift).max() > .01800001 or abs(delta).max() > .550001):
        raise ValueError('World update exceeds pose bounds')
    if mode != 'noworld' and abs(after[:, 0, 3:5]).max() > 1.e-8:
        raise ValueError('The settled target was expected to be level')
    cost = f['world_cost_m']
    if not np.isfinite(cost) or abs(cost) > .025000001 or f['fork_cost_m'] != 0.:
        raise ValueError('Invalid world charge or nonzero V68 fee')
    if mode == 'noworld' and (cost != 0. or delta.any() or not np.array_equal(before, after)):
        raise ValueError('World update in the control arm')
    if mode == 'nolearn' and any(f[k] != 0. for k in previous.OMIT['learn']):
        raise ValueError('A learned cost survived the ablation')
    return dict(f, path=f['unrotated'], cost_m=f['cost_m']-cost)


def legacy(plans, mode):
    """Separate each new term before checking the frozen predecessor's cost identity."""
    tag = 'noreach' if mode == 'nolearn' else mode
    result = []
    for plan in plans:
        h = plan.get('horizon')
        if h is None:
            result.append(plan)
            continue
        if mode == 'v46':
            if (set(h) & {'gpu', 'generated', 'screened', 'kept', 'rotation', 'fork'}
                    or any('world_cost_m' in f for f in h['finalists'])):
                raise ValueError('Baseline contains V72 interventions')
            result.append(plan)
            continue
        if (h['fork'] is not False or h['tested_children'] != 0
                or h['rotation'] is not (mode != 'noworld') or h['learning']['mode'] != mode):
            raise ValueError('Inconsistent model or search control')
        a, b, c = h['generated'], h['screened'], h['kept']
        if (type(h['gpu']) is not bool or not all(type(t) is int for t in (a, b, c))
                or not (0 <= a <= min(b, 8) and 0 <= c <= b) or (mode == 'nogen' and a)):
            raise ValueError('Invalid first-layer candidate counts')
        pool = [original(f, mode) for f in h['finalists']]
        result.append(dict(plan, horizon=dict(h, finalists=pool, learning=dict(h['learning'], mode=tag))))
    return result, tag


def library_matches(h, proposed):
    """Exact equality detects transported commands without claiming exclusive provenance."""
    if len(proposed) != h['generated'] or len(proposed) > 8:
        raise ValueError('Library proposals differ from the recorded count')
    if h['kept']+h['counterfactuals'] != h['levels'][0]['proposed']:
        raise ValueError('First-layer refinement count disagrees with screening')
    ids = [j for j, f in enumerate(h['finalists']) if f['body'] == 0
           and any(np.array_equal(f['commands'][0], row) for row in proposed)]
    return dict(library_reviewed=bool(ids),
                library_feasible=any(h['finalists'][j]['feasible'] for j in ids),
                library_selected=h['selected'] in ids)


def annotate(row, plans, mode, goal, archive, *, inferred, bank, project=legacy, fee=world_fee):
    projected, tag = project(plans, mode)
    prior.annotate(row, projected, tag, goal, archive, inferred=inferred)
    # Older yaw-only corrections preserved position. V72 also changes XY, so the
    # terminal checkpoint and its feasibility diagnosis must use the deployed paths.
    with np.load(archive, allow_pickle=False) as z:
        if row['probe']['executed']:
            hi = int(z['ticks'][1])
            impulses = z['paddle'][:hi].astype(float)
            row['probe'].update(hand_ns=float(impulses.sum()),
                                early_ns=float(impulses[z['phase'][:hi] < 2].sum()))
        if mode == 'v46':
            return
        centers = z['state'][z['ticks'], 0, :2].astype(float)
        observed = z['observed']
    row['after'] = {str(k): checkpoints._checkpoint(row, plans, centers, goal, k)
                    for k in checkpoints.CHECKPOINTS}
    row['category'] = classify(row)
    for s in row['searches']:
        k = s['stroke']
        plan = plans[k]
        h = plan['horizon']
        if h['generated'] and not h['adaptive']:
            raise ValueError('Library expansion outside the final two decisions')
        proposed = []
        if h['adaptive'] and mode != 'nogen':
            frame = contact.frame(observed[k], inferred)
            proposed = library.propose(bank, observed[k], observed[0], goal, plan['estimated_friction'],
                                       frame, last=k == 4)
        s.update(library_matches(h, proposed))
        for f in h['finalists']:
            if not np.isclose(f['world_cost_m'], fee(f, goal), rtol=0., atol=1.e-10):
                raise ValueError('World score disagrees with corrected endpoint')
        s.update({key: h[key] for key in ('gpu', 'generated', 'screened', 'kept')})
        changes = previous.switches(h, robot.BUDGET-s['stroke'], goal, mode)
        if changes is None:
            continue
        chosen = h['finalists'][h['selected']]
        alternative = min((r for r in h['finalists'] if r['feasible']),
                          key=lambda r: r['cost_m']-r['world_cost_m'])
        s.update(switches=changes, reach_changed=changes['reach'],
                 world_changed=chosen['commands'][0] != alternative['commands'][0])
        s['adjustments'].update(world_cost_m=chosen['world_cost_m'], yaw_delta=chosen['yaw_delta'])


def partition(rows):
    calls = [pair for row in rows for pair in call_types(row)]
    parts = {}
    for kind in CALLS:
        times = [ms for k, ms in calls if k == kind]
        parts[kind] = timing(times)
        metrics.deadline(parts[kind], times)
    return parts


def latency(rows, draws):
    """Keep long and short trials intact while resampling their pooled call P95."""
    times = np.full((len(rows), 5), np.nan)
    for i, row in enumerate(rows):
        values = row['planning_ms']
        times[i, :len(values)] = values
    ordered = np.sort(times[draws].reshape(len(draws), -1), axis=1)
    n = np.isfinite(ordered).sum(axis=1)
    q = np.maximum(n-1, 0)*.95
    i = np.arange(len(draws))
    lo, hi = ordered[i, np.floor(q).astype(int)], ordered[i, np.ceil(q).astype(int)]
    return lo+(hi-lo)*(q % 1.)


def generation(searches):
    return dict(searches=len(searches), gpu_calls=sum(s['gpu'] for s in searches),
                selected=sum(bool(s['queue_length']) for s in searches),
                world_changed=sum(s.get('world_changed', False) for s in searches),
                with_proposals=sum(s['generated'] > 0 for s in searches),
                **{k: sum(s[k] for s in searches) for k in
                   ('generated', 'screened', 'kept', 'library_reviewed', 'library_feasible', 'library_selected')})


def study(cases, modes):
    result = previous.study(cases, modes)
    result['impulse_review'] = impulse_review(cases, modes)
    draws = indices(cases)
    samples = {}
    for mode in modes:
        rows = [c[mode] for c in cases]
        info = result[mode]
        info['call_types'] = partition(rows)
        if sum(x['decisions'] for x in info['call_types'].values()) != info['all_calls']['decisions']:
            raise ValueError('Unaccounted planner call')
        samples[mode] = latency(rows, draws)
        ci = previous.timing_interval(samples[mode])
        info['all_calls'].update(p95_ci95_ms=ci['ci95'], valid_draws=ci['valid_draws'])
        if mode != 'v46':
            searches = [s for row in rows for s in row['searches']]
            info['generation'] = dict(overall=generation(searches), by_push={
                str(k+1): generation([s for s in searches if s['stroke'] == k]) for k in range(1, 5)})
    for a, b in combinations(modes, 2):
        left, right = [result[m]['all_calls']['p95_ms'] for m in (a, b)]
        change = None if left is None or right is None else left-right
        result['paired'][f'{a}_vs_{b}']['all_calls_p95_ms'] = dict(
            improvement=change, **previous.timing_interval(samples[a]-samples[b]))
    return result


def scene(inferred, block, split):
    _, _, friction, ids = robot.protocol(block)[1][split]
    stats = _scan_errors(inferred, robot.arm_layout(split, block))
    if (len(inferred) != 3 or stats['inferred_tiles'] != stats['reference_tiles']
            or not np.all(np.asarray(stats['hausdorff_mm']) <= 1.e-4)):
        raise ValueError(f'Unexpected footprint in {block}/{split}')
    return dict(target_friction=friction, footprint_ids=list(ids), **stats)


def evaluate(src, block, split, *, partial=False):
    if split not in verify_schedule(robot, block)[0]:
        raise ValueError('Scene outside requested block')
    src = Path(src)
    extra = dict(policy=robot.POLICY, onset=robot.ONSET, v51=v51.MODEL,
                 terminal=robot.TERMINAL, budget=robot.PREVIOUS, seed=robot.SEED,
                 world=robot.WORLD, library=robot.LIBRARY)
    inferred = _scan(src/'scan.npz', read(src/'manifest.json')['scan_sha256'])[2]
    cases, modes, seed = common.collect(src, block, split, partial=partial, bench=robot,
        select=servo.select, extra=extra, annotate=bind(annotate, inferred=inferred, bank=library.load()))
    return dict(**study(cases, modes), seed=seed, cases=cases, scene=scene(inferred, block, split))


def evaluate_both(root, block):
    """The qualification API keeps its name. Test blocks always require four groups."""
    families, modes, _ = verify_schedule(robot, block)
    groups = {s: evaluate(Path(root)/block/s, block, s) for s in families}
    cases = [row for group in groups.values() for row in group.pop('cases')]
    result = dict(**study(cases, modes), cases=cases, cohorts=groups, stroke_budget=robot.BUDGET)
    verify_cases(result, block)
    return result


def summarize(studies):
    primary = studies['paired']
    total = common.telemetry(studies, robot)
    rows = [c[m] for block in TEST for c in studies[block]['cases'] for m in DESIGN[block][2]]
    metrics.timings(total, rows)
    total['call_types'] = partition(rows)
    return dict(layouts=primary['layouts'], ablation_layouts=studies['ablate']['layouts'],
                bootstrap=BOOTSTRAP, seed=SEED, v46=primary['v46'], full=primary['full'],
                paired=primary['paired'], targets=targets(primary['full']),
                impulse_review=primary['impulse_review'],
                all_runs=total, unique_layouts=robot.independence(),
                scenes={s: g['scene'] for s, g in primary['cohorts'].items()})


def audit(root, *, publish=False):
    return common.audit(root, publish=publish, evaluate_both=evaluate_both,
                        summarize=summarize, independence=robot.independence)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--block', choices=DESIGN)
    cli.add_argument('--split', choices=FAMILIES)
    cli.add_argument('--partial', action='store_true')
    args = cli.parse_args()
    if (args.publish and args.block) or (args.split and not args.block) or (args.partial and not args.split):
        cli.error('Choose --block [--split NAME [--partial]] for inspection or --publish for a full run')
    if args.split:
        src = args.root if (args.root/'manifest.json').exists() else args.root/args.block/args.split
        result = evaluate(src, args.block, args.split, partial=args.partial)
    elif args.block:
        result = evaluate_both(args.root, args.block)
    else:
        result = audit(args.root, publish=args.publish)
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, indent=2, allow_nan=False))
