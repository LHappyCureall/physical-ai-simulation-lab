"""Verify the V64 physical study and summarize probing, reachability and timing."""
from argparse import ArgumentParser
from collections import Counter
from functools import partial as bind
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from budget_lab import score as v60, score_metrics as metrics
from continual_lab import robot as v51, score as logged
from horizon_lab.score_metrics import calibration
from passage_lab import score as common, servo
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import read
from reach_lab import contact
from refine_lab.score_metrics import indices
from unified_lab.arm_score import _scan, _scan_errors
from . import robot
from .score_protocol import DESIGN, FAMILIES, TEST, finish, verify_cases, verify_schedule


def scene(inferred, block, split):
    _, _, friction, ids = robot.protocol(block)[1][split]
    stats = _scan_errors(inferred, robot.arm_layout(split, block))
    if (len(inferred) != 3 or stats['inferred_tiles'] != stats['reference_tiles']
            or not np.all(np.asarray(stats['hausdorff_mm']) <= 1.e-4)):
        raise ValueError(f'Unexpected footprint in {block}/{split}')
    return dict(target_friction=friction, footprint_ids=list(ids), **stats)


def options(h, mode, remaining):
    """Verify the new cost separately, then check the original V60 decomposition."""
    if mode == 'v46':
        if 'adaptive' in h or any('reach_cost_m' in r for r in h['finalists']):
            raise ValueError('The frozen baseline received a V64 option')
        return v60.options(h, mode, remaining)
    active = remaining <= 2 and mode != 'noexpand'
    rays = h['extra_rays']
    if (h['adaptive'] is not active or type(rays) is not int or rays < 0
            or (not active and rays)):
        raise ValueError('Wrong expansion option')
    original = []
    probabilities = [r['reach'] for r in h['finalists'] if r['feasible']]
    center = np.mean(probabilities) if probabilities else 0.
    weight = .009 if remaining == 2 else .005 if remaining == 1 else .002
    for r in h['finalists']:
        delta = r['reach_cost_m']
        expected = 0. if mode == 'noreach' else -weight*np.clip(r['reach']-center, -.5, .5)
        if (not np.isfinite(delta) or not 0. <= r['reach'] <= 1.
                or not np.isclose(delta, expected, rtol=0., atol=1.e-10)):
            raise ValueError('Wrong terminal reachability score')
        original.append(dict(r, cost_m=r['cost_m']-delta))
    v60.options(dict(h, finalists=original), mode, remaining)


def opening(plan, mode, z):
    """Report true first-stroke contact before lateral motion on all three bodies."""
    clearance = plan.get('clearance')
    issued = bool(plan.get('commands'))
    enabled = mode not in ('v46', 'noprobe')
    if ((not enabled and clearance is not None) or (enabled and issued and not clearance)):
        raise ValueError('Wrong probe policy')
    modified = False
    if clearance is not None:
        if (clearance['accepted'] is not issued or not np.isfinite(clearance['before_mm'])
                or not np.isclose(clearance['margin_mm'], 8., rtol=0., atol=1.e-8)):
            raise ValueError('Invalid probe clearance log')
        if issued:
            gap = clearance['after_mm']
            modified = plan['commands'][0] != clearance['original']
            if (not np.isfinite(gap) or gap < clearance['margin_mm']-1.e-7
                    or modified != clearance['modified']):
                raise ValueError('Probe violates its clearance margin')
    result = dict(executed=issued, modified=modified, clearance=clearance)
    if not issued:
        return result
    hi = int(z['ticks'][1])
    phase = z['phase'][:hi]
    impulses = z['paddle'][:hi].astype(float)
    xy = z['state'][[0, hi], 0, :2].astype(float)
    return dict(**result,
                any_early=bool((impulses[phase < 2] > 1.e-7).any()),
                descent=bool((impulses[phase == 1, 0] > 1.e-7).any()),
                target_ns=float(impulses[:, 0].sum()),
                shift_mm=float(1000*np.linalg.norm(xy[1]-xy[0])))


def geometry(plan, observed, inferred):
    """Check both logged gaps against the scan, never against true object poses."""
    guard = plan['clearance']
    frame = contact.frame(observed, inferred)
    tiles, normals, half = frame
    old = np.array(guard['original'], float)

    def gap(cmd):
        sep = np.abs((tiles-cmd[:2])@normals.transpose(0, 2, 1))-half[:, None]
        return 1000*sep.max(axis=2).min()

    np.testing.assert_allclose(gap(old), guard['before_mm'], atol=1.e-5, rtol=0.)
    if guard['accepted']:
        cmd = np.array(plan['commands'])
        if cmd.shape != (1, 5) or not contact.screen(frame, cmd, .008-1.e-9)[0]:
            raise ValueError('Invalid approach or sweep for the scanned geometry')
        np.testing.assert_allclose(gap(cmd[0]), guard['after_mm'], atol=1.e-5, rtol=0.)


def annotate(row, plans, mode, goal, archive, *, inferred):
    logged._annotate(row, plans, mode, goal, archive, event_prior=None)
    with np.load(archive, allow_pickle=False) as z:
        row['probe'] = opening(plans[0] if plans else {}, mode, z)
        if row['probe']['clearance'] is not None:
            geometry(plans[0], z['observed'][0], inferred)
    for s in row['searches']:
        h = plans[s['stroke']]['horizon']
        options(h, mode, robot.BUDGET-s['stroke'])
        s['proposed'] = sum(level['proposed'] for level in h['levels'])
        if mode == 'v46':
            continue
        s.update(joint=h['learning']['joint'], adaptive=h['adaptive'], extra_rays=h['extra_rays'])
        if s['joint']:
            s.update(predecessors=h['predecessors'], expanded_parents=h['expanded_parents'])
        if h['selected'] is not None:
            win = h['finalists'][h['selected']]
            other = min((f for f in h['finalists'] if f['feasible']),
                        key=lambda f: f['cost_m']-f['reach_cost_m'])
            s['reach_changed'] = win['commands'][0] != other['commands'][0]
            first = h['finalists'][h['learning']['prior_pick']]['commands'][0]
            s['changed_after_response'] = win['commands'][0] != first
            s['adjustments'] = {k: win[k] for k in ('value', 'logit', *v60.COSTS, 'reach', 'reach_cost_m')}


def reach(rows):
    """Score selected-action probability against eventual joint success on its episode."""
    result = {}
    for k in range(1, 5):
        searches = [(s, r['success']) for r in rows for s in r['searches'] if s['stroke'] == k]
        picked = [(s['adjustments']['reach'], ok) for s, ok in searches if s['queue_length']]
        stats = calibration([p for p, _ in picked], [y for _, y in picked])
        stats['successes'] = stats.pop('breaches')
        result[str(k+1)] = dict(searches=len(searches), adaptive=sum(s['adaptive'] for s, _ in searches),
                                changed=sum(s.get('reach_changed', False) for s, _ in searches),
                                extra_rays=sum(s['extra_rays'] for s, _ in searches),
                                allowed=sum(s['allowed'] for s, _ in searches), calibration=stats)
    return result


def study(cases, modes):
    result = v60.study(cases, modes)
    for mode in modes:
        rows = [c[mode] for c in cases]
        probes = [r['probe'] for r in rows if r['probe']['executed']]
        info = result[mode]
        info['probe'] = dict(executed=len(probes), changed=sum(p['modified'] for p in probes),
                             target_descent=sum(p['descent'] for p in probes),
                             any_early=sum(p['any_early'] for p in probes),
                             high_ns=sum(p['target_ns'] >= 1. for p in probes),
                             short_motion=sum(p['shift_mm'] < 10. for p in probes))
        info['finish'] = dict(Counter(finish(r) for r in rows))
        if info['finish'].get('recovered', 0) != info['terminal']['recovered']:
            raise ValueError('Fifth-push diagnoses do not match the recovery count')
        if mode != 'v46':
            info['reach'] = reach(rows)
    draws = indices(cases)
    for a, b in combinations(modes, 2):
        early = np.array([[int(c[m]['probe'].get('any_early', False)) for m in (a, b)] for c in cases])
        d = early[:, 0]-early[:, 1]
        result['paired'][f'{a}_vs_{b}']['early_contact'] = dict(
            left_only=int((d > 0).sum()), right_only=int((d < 0).sum()),
            improvement=float(d.mean()), ci95=common._interval(d[draws].mean(1)))
    return result


def evaluate(src, block, split, *, partial=False):
    if split not in verify_schedule(robot, block)[0]:
        raise ValueError('Scene outside requested block')
    src = Path(src)
    extra = dict(policy=robot.POLICY, onset=robot.ONSET, v51=v51.MODEL,
                 terminal=robot.TERMINAL, budget=robot.PREVIOUS, seed=robot.SEED)
    inferred = _scan(src/'scan.npz', read(src/'manifest.json')['scan_sha256'])[2]
    cases, modes, seed = common.collect(src, block, split, partial=partial, bench=robot,
        select=servo.select, extra=extra, annotate=bind(annotate, inferred=inferred))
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
    return dict(layouts=primary['layouts'], ablation_layouts=studies['ablate']['layouts'],
                bootstrap=BOOTSTRAP, seed=SEED, v46=primary['v46'], full=primary['full'],
                paired=primary['paired'], targets=metrics.targets(primary['full']),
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
