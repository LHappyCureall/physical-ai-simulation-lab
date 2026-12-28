"""Score independent V46 Panda recordings and paired failure diagnostics."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from horizon_lab import score as horizon
from horizon_lab import robot as v40
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import HZ, BOOTSTRAP, SEED
from pose_lab.audit import compare, read
from reach_lab.robot import references
from refine_lab import robot as v42, score as refine
from refine_lab.score_metrics import indices, timing
from sequence_lab import robot as v38
from steer_lab import robot as v44
from unified_lab.arm_score import _scan
from . import robot, servo


def _key(layout):
    pose, goal, _ = layout
    return tuple(np.r_[pose[:, :2].ravel(), goal].round(7))


def independence(*additional):
    """Check scheduled centers and goals, irrespective of mass or controller."""
    seen = set()
    counts = {}
    for label, module, blocks in (('v38', v38, v38.BLOCKS),
                                   ('v40', v40, (*v40.BLOCKS, 'reserve')),
                                   ('v42', v42, v42.BLOCKS),
                                   ('v44', v44, v44.BLOCKS),
                                   ('v46', robot, robot.BLOCKS), *additional):
        start = len(seen)
        for block in blocks:
            source = module.protocol(block)[2]
            for split in ('low', 'high'):
                for reset in source(split):
                    k = _key(reset)
                    if k in seen:
                        raise ValueError(f'Layout repeated in {label}/{block}/{split}')
                    seen.add(k)
        counts[label] = len(seen)-start
    return counts


def _forecast(plan, goal):
    """Use the next stroke of each reviewed path. Later commands can be replanned."""
    def distance(p):
        return float(1000*np.linalg.norm(np.asarray(p, dtype=float)[0, 0, :2]-goal))

    if 'sequence' in plan:
        paths = [q[0] for q in plan['sequence']['paths']]
    else:
        paths = [q['path'] for q in plan['horizon']['finalists'] if q['feasible']]
    if not paths:
        raise ValueError('An executed stroke requires a reviewed path')
    return dict(predicted_mm=distance(plan['predicted']),
                best_reviewed_mm=min(map(distance, paths)), reviewed_paths=len(paths))


def _diagnose(row, plans, mode, goal, *, select=servo.select):
    """Separate never seeing a terminal candidate from selecting or executing one."""
    n = len(row['strokes'])
    rates = {}
    for k, plan in enumerate(plans):
        if 'horizon' in plan:
            horizon_log = plan['horizon']
            if (horizon_log['stage'] == 'finish') != (horizon_log['cap'] == 1):
                raise ValueError('Wrong stage for this horizon')
            for f in horizon_log['finalists']:
                if mode == 'direct' and (f['body'] or f['detour_bonus_mm'] != 0.):
                    raise ValueError('Direct ablation considered a move or awarded a detour bonus')
                if (not np.isfinite(f['policy_cost_mm']) or
                        (mode == 'novalue' and f['policy_cost_mm'] != 0.)):
                    raise ValueError('Invalid failure-policy adjustment')
                if not (0. <= f['q'] <= 1. and 0. <= f['risk'] <= 1.
                        and 0. <= f['predicted_hit_mass'] <= 1.+1.e-12):
                    raise ValueError('Invalid reachability or risk')
        policy = select(mode, k, plan)
        if policy is None:
            rate = 0.
        else:
            command = np.asarray(plan['commands'][0])
            end = int(HZ*command[4])
            rate = 7.5 if policy is servo.Sparse else 15.
            if getattr(policy, 'include_lift', False):
                end = round(HZ*(command[4]+.16))
                rate = float(policy.hz)
                if rate not in (15., 30.) or rate*policy.period != HZ:
                    raise ValueError('Invalid guarded camera period')
            offsets = list(policy.schedule(command))
            if offsets != list(range(48, end, int(HZ/rate))):
                raise ValueError('Unexpected visual cadence')
            if offsets:
                rates[k] = rate
        if plan['requested_hz'] != rate:
            raise ValueError('Requested camera rate differs from policy')
    if set(rates) != {f['stroke'] for f in row['servo']}:
        raise ValueError('Missing servo feedback')
    for f in row['servo']:
        f['hz'] = rates[f['stroke']]

    first = 'none'
    for s in row['searches']:
        if not s['queue_length']:
            continue
        k = s['stroke']
        if k == 1:
            first = s['route']
        s.update(**_forecast(plans[k], goal))
        if 'horizon' in plans[k]:
            h = plans[k]['horizon']
            chosen = h['finalists'][h['selected']]
            for key in ('policy_cost_mm', 'detour_bonus_mm', 'predicted_hit_mass'):
                s[key] = chosen[key]
        # Terminal error of the proposed queue is a prediction only.
        end = np.asarray(plans[k]['predicted'][-1][0][:2])
        s['queue_end_mm'] = float(1000*np.linalg.norm(end-goal))
    exhausted = n == robot.BUDGET
    if exhausted and (not row['searches'] or row['searches'][-1]['stroke'] != n-1
                      or row['searches'][-1]['queue_length'] != 1):
        raise ValueError('Missing final single-stroke decision')
    row['first_route'] = first
    row['goal_only'] = row['final_mm'] > 10. and row['peak_mm'] <= 20.
    row['shortfall_mm'] = max(0., -row['longitudinal_mm'])
    row['last_rejected'] = any(s['stroke'] == robot.BUDGET-1 and not s['queue_length']
                               for s in row['searches'])
    row['last_chance'] = None
    if exhausted:
        last = row['searches'][-1]
        row['last_chance'] = dict(predicted_mm=last['predicted_mm'], q=last['q'],
                                  best_reviewed_mm=last['best_reviewed_mm'],
                                  measured_mm=row['final_mm'])
    return row


def _last_summary(rows):
    last = [r['last_chance'] for r in rows if r['last_chance'] is not None]
    return dict(trials=len(rows), exhausted=len(last),
                rejected_last_search=sum(r['last_rejected'] for r in rows),
                mean_q=refine._mean([r for r in last if r['q'] is not None], 'q'),
                no_reviewed_hit=sum(q['best_reviewed_mm'] > 10. for q in last),
                selected_miss_with_alternative=sum(q['best_reviewed_mm'] <= 10. < q['predicted_mm'] for q in last),
                selected_hit=sum(q['predicted_mm'] <= 10. for q in last),
                **{f'mean_{key}': refine._mean(last, key)
                   for key in ('predicted_mm', 'measured_mm', 'best_reviewed_mm')})


def _diagnostics(rows):
    fails = [r for r in rows if r['goal_only']]
    decisions = [s for r in rows for s in r['searches'] if 'policy_cost_mm' in s]
    opening = [s for s in decisions if s['stroke'] == 1]
    reachability = dict(scored=len(decisions), mean_q=refine._mean(decisions, 'q'),
                        mean_first_q=refine._mean(opening, 'q'),
                        mean_policy_cost_mm=refine._mean(decisions, 'policy_cost_mm'),
                        mean_detour_bonus_mm=refine._mean(decisions, 'detour_bonus_mm'))
    routes = {}
    for route in ('direct', 'detour', 'move', 'none'):
        group = [r for r in rows if r['first_route'] == route]
        routes[route] = dict(trials=len(group), successes=sum(r['success'] for r in group),
                             breaches=sum(r['peak_mm'] > 20. for r in group),
                             mean_final_mm=refine._mean(group, 'final_mm'))
    return dict(mean_longitudinal_mm=refine._mean(rows, 'longitudinal_mm'),
                mean_shortfall_mm=refine._mean(rows, 'shortfall_mm'),
                short_over_10_mm=sum(r['shortfall_mm'] > 10. for r in rows),
                goal_only_short=sum(r['shortfall_mm'] > 0. for r in fails),
                first_route=routes, reachability=reachability, last_chance=_last_summary(rows),
                goal_only_last_chance=_last_summary(fails))


def _rates(info, rows):
    # Keep a separate denominator for each sampling period.
    info.pop('nominal_hz', None)
    info.pop('updates_over_period', None)
    rates = {7.5, 15.} | {f['hz'] for r in rows for f in r['servo']}
    for hz in sorted(rates):
        selected = [[f for f in r['servo'] if f['hz'] == hz] for r in rows]
        frames = [f for trial in selected for f in trial]
        info[str(hz)] = dict(frames=len(frames),
                             strokes=sum(len({f['stroke'] for f in trial}) for trial in selected),
                             over_period=sum(f['ms'] > 1000./hz for f in frames))
    return info


def _pooled(rows, draws):
    """Use identical stratified layout draws for unequal-length trajectory samples."""
    result = {}
    for label in ('forecast', 'consecutive'):
        groups = [[s['target_error_deg'] for s in row['searches']
                   if s['queue_length'] and (label == 'forecast' or s['consecutive'])] for row in rows]
        sums = np.array([sum(g) for g in groups])[draws].sum(1)
        counts = np.array(list(map(len, groups)))[draws].sum(1)
        result[label+'_deg'] = np.divide(sums, counts, out=np.full(len(draws), np.nan), where=counts > 0)
    groups = [[s['planning_ms'] for s in row['searches']] for row in rows]
    t = np.full((len(rows), max(1, max(map(len, groups)))), np.nan)
    for i, group in enumerate(groups):
        t[i, :len(group)] = group
    ordered = np.sort(t[draws].reshape(len(draws), -1), axis=1)
    at = .95*np.maximum(0, np.isfinite(ordered).sum(1)-1)
    k = np.arange(len(draws))
    low, high = ordered[k, np.floor(at).astype(int)], ordered[k, np.ceil(at).astype(int)]
    result['search_p95_ms'] = low+(high-low)*(at % 1.)
    shortfall = np.array([r['shortfall_mm'] for r in rows])[draws]
    result['shortfall_mm'] = shortfall.mean(1)
    result['undershoot_rate'] = (shortfall > 10.).mean(1)
    return result


def _interval(draws):
    return np.percentile(draws, [2.5, 97.5]).tolist() if np.isfinite(draws).all() else None


def study(cases, modes):
    out = refine._study(cases, modes)
    draws = indices(cases)
    boots, values = {}, {}
    for mode in modes:
        rows = [c[mode] for c in cases]
        m = out[mode]
        m.update(**_diagnostics(rows))
        _rates(m['servo'], rows)
        boots[mode] = _pooled(rows, draws)
        m['undershoot_rate'] = m['short_over_10_mm']/len(rows)
        m['undershoot_rate_ci95'] = _interval(boots[mode]['undershoot_rate'])
        values[mode] = dict(shortfall_mm=m['mean_shortfall_mm'], undershoot_rate=m['undershoot_rate'],
                            search_p95_ms=m['search']['p95_ms'])
        m['search']['p95_ci95_ms'] = _interval(boots[mode]['search_p95_ms'])
        for group in ('forecast', 'consecutive'):
            key = group+'_deg'
            values[mode][key] = m[group]['target_error_deg']
            m[group]['target_ci95_deg'] = _interval(boots[mode][key])
    for a, b in combinations(modes, 2):
        pair = out['paired'][f'{a}_vs_{b}']
        for metric, x in values[a].items():
            y = values[b][metric]
            change = x-y if x is not None and y is not None else None
            pair[metric] = dict(improvement=change, ci95=_interval(boots[a][metric]-boots[b][metric]))
    return out


def collect(src, block, split, *, partial, bench, select, extra=None, annotate=None):
    """Audit the common five-stroke protocol, then add version-specific diagnostics."""
    src = Path(src)
    meta = read(src/'manifest.json')
    modes, splits, source = bench.protocol(block)
    layouts = list(source(split))
    if partial:
        subset = meta['modes']
        if not subset or not set(subset) <= set(modes) or len(set(subset)) != len(subset):
            raise ValueError('Unknown or repeated controller')
        modes = subset
        layouts = layouts[:len(meta['recordings'])//len(modes)]
    names = [f'{mode}-{i:03d}' for i in range(len(layouts)) for mode in modes]
    expected = dict(block=block, split=split, seed=splits[split][0], modes=list(modes),
                    recordings=names, hz=HZ, servo_hz=15, servo_low_hz=7.5, stroke_budget=robot.BUDGET)
    if not partial:
        expected['renders'] = 6
    if bench.BUDGET != robot.BUDGET or not layouts or any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError('Wrong protocol or incomplete matched trial set')
    checkpoints = dict(model=bench.MODEL, prior=bench.PRIOR, event=bench.EVENT,
                       hard=bench.HARD, uniform=bench.UNIFORM, viability=bench.VIABILITY)
    if extra:
        checkpoints.update(extra)
    hashes = {k+'_sha256': digest(v) for k, v in checkpoints.items()}
    if any(meta.get(k) != v for k, v in {**hashes, **references(bench.PRIOR)}.items()):
        raise ValueError('Mismatched predictor or policy')
    scan = _scan(src/'scan.npz', meta['scan_sha256'])
    cases = []
    for i, layout in enumerate(layouts):
        case = dict(block=block, split=split, case=i)
        for mode in modes:
            row = refine._trial(src, meta, i, mode, layout, scan, select_servo=select, shared=True)
            plans = read(src/f'{mode}-{i:03d}.json')['plans']
            case[mode] = _diagnose(row, plans, mode, layout[1], select=select)
            if annotate:
                annotate(row, plans, mode, layout[1], src/f'{mode}-{i:03d}.npz')
        cases.append(case)
    return cases, modes, meta['seed']


def evaluate(src, block, split, *, partial=False):
    cases, modes, seed = collect(src, block, split, partial=partial, bench=robot, select=servo.select)
    return dict(**study(cases, modes), seed=seed, cases=cases)


def evaluate_both(root, block, *, evaluate=evaluate, study=study, bench=robot):
    groups = {s: evaluate(Path(root)/block/s, block, s) for s in ('low', 'high')}
    cases = [r for group in groups.values() for r in group.pop('cases')]
    return dict(**study(cases, bench.protocol(block)[0]), cases=cases,
                cohorts=groups, stroke_budget=bench.BUDGET)


def telemetry(studies, bench):
    trials = [c[m] for b in bench.BLOCKS for c in studies[b]['cases'] for m in bench.protocol(b)[0]]
    total = horizon._telemetry(trials)
    total.update(search=timing([s['planning_ms'] for r in trials for s in r['searches']]),
                 all_calls=timing([t for r in trials for t in r['planning_ms']]),
                 servo=_rates(refine._servo_summary(trials), trials))
    return total


def summarize(studies):
    primary = studies['paired']
    full = primary['full']
    return dict(layouts=primary['layouts'], ablation_layouts=studies['ablate']['layouts'],
                bootstrap=BOOTSTRAP, seed=SEED, v38=primary['v38'], full=full, paired=primary['paired'],
                targets=dict(success_rate=full['successes']/full['trials'],
                             at_least_half=2*full['successes'] >= full['trials'],
                             search_p95_under_150_ms=full['search']['p95_under_150_ms']),
                all_runs=telemetry(studies, robot), unique_layouts=independence())


def audit(root, *, publish=False, evaluate_both=evaluate_both, summarize=summarize, independence=independence):
    """Both versions have a paired block and a separate ablation block."""
    root = Path(root)
    folder = root/'scores'
    independence()
    before = refine.sources(root)
    if publish:
        if any((folder/f'{k}.json').exists() for k in (*robot.BLOCKS, 'summary', 'sources')):
            raise FileExistsError('Choose a new destination before publication')
    else:
        compare(before, read(folder/'sources.json'), 'captures')
    studies = {k: evaluate_both(root, k) for k in robot.BLOCKS}
    reports = dict(**studies, summary=summarize(studies), sources=before)
    if refine.sources(root) != before:
        raise RuntimeError('Recordings changed while scoring')
    for k, value in reports.items():
        target = folder/f'{k}.json'
        if publish:
            save(target, value)
        else:
            compare(value, read(target), k)
    return reports['summary']


def main(description, evaluate=evaluate, evaluate_both=evaluate_both, audit=audit):
    cli = ArgumentParser(description=description)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--block', choices=list(robot.BLOCKS))
    cli.add_argument('--split', choices=['low', 'high', 'dev'])
    cli.add_argument('--partial', action='store_true', help='Inspect an incomplete development split only')
    args = cli.parse_args()
    if (args.publish and args.block) or (args.split and not args.block) or (args.partial and not args.split):
        cli.error('Choose --block [--split NAME [--partial]] for inspection, --publish for a complete run')
    if args.split:
        src = args.root if args.partial and (args.root/'manifest.json').exists() else args.root/args.block/args.split
        result = evaluate(src, args.block, args.split, partial=args.partial)
        result.pop('cases')
    elif args.block:
        result = evaluate_both(args.root, args.block)
        result.pop('cases')
        result.pop('cohorts')
    else:
        result = audit(args.root, publish=args.publish)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(__doc__)
