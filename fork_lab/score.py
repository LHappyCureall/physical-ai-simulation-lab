"""Audit the V68 branch controller and fifth-push deadline on matched layouts."""
from argparse import ArgumentParser
from functools import partial as bind
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from budget_lab import score_metrics as metrics
from clearance_lab import score as prior
from continual_lab import robot as v51
from passage_lab import score as common, servo
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import read
from refine_lab.score_metrics import indices
from unified_lab.arm_score import _scan, _scan_errors
from . import robot
from .score_protocol import DESIGN, FAMILIES, TEST, fifth, targets, verify_cases, verify_schedule


def unrotated(f, mode, remaining):
    """Validate the added yaw and branch terms, then expose V64's cost decomposition."""
    delta = np.asarray(f['yaw_delta'], float)
    original = np.asarray(f['unrotated'], float)
    corrected = np.asarray(f['path'], float)
    n = len(f['commands'])
    if (delta.shape != (n,) or corrected.shape != (n, 3, 7) or original.shape != corrected.shape
            or not all(np.isfinite(x).all() for x in (original, corrected, delta))):
        raise ValueError('Wrong orientation correction shape')
    if np.max(abs(delta)) > .24+1.e-9:
        raise ValueError('Yaw correction outside model bound')
    if mode == 'norotation' and delta.any():
        raise ValueError('Yaw correction in the ablation')
    # Yaw acts on the target by left multiplication. Quaternion signs are immaterial.
    np.testing.assert_allclose(original[:, 1:], corrected[:, 1:], rtol=0., atol=1.e-8)
    np.testing.assert_allclose(original[:, 0, :3], corrected[:, 0, :3], rtol=0., atol=1.e-8)
    for path in (original, corrected):
        np.testing.assert_allclose(np.linalg.norm(path[..., 3:], axis=-1), 1., rtol=0., atol=2.e-5)
    expected = Rotation.from_euler('z', delta)*Rotation.from_quat(original[:, 0, 3:])
    if np.any((expected.inv()*Rotation.from_quat(corrected[:, 0, 3:])).magnitude() > 1.e-6):
        raise ValueError('Reported yaw differs from the updated path')
    cost = f['fork_cost_m']
    if not np.isfinite(cost) or ((remaining != 2 or mode == 'nofork') and cost != 0.):
        raise ValueError('Branch term outside its intervention')
    if mode == 'nolearn' and any(f[k] != 0. for k in ('budget_cost_m', 'policy_cost_delta_m', 'reach_cost_m')):
        raise ValueError('A learned cost survived the ablation')
    return dict(f, path=f['unrotated'], cost_m=f['cost_m']-cost)


def legacy(plans, mode):
    """Project to V64 only after checking V68 labels. The V56 yaw term stays active."""
    tag = {'norotation': 'full', 'nolearn': 'noreach'}.get(mode, mode)
    result = []
    for k, plan in enumerate(plans):
        h = plan.get('horizon')
        if h is None:
            result.append(plan)
            continue
        if mode == 'v46':
            if any({'unrotated', 'yaw_delta', 'fork_cost_m'} & set(f) for f in h['finalists']):
                raise ValueError('Baseline contains V68 predictions')
            result.append(plan)
            continue
        active = k == 3 and mode != 'nofork'
        tested = h['tested_children']
        if (h['fork'] is not active or h['rotation'] is not (mode != 'norotation')
                or type(tested) is not int or tested < 0 or tested % 25 or (not active and tested)):
            raise ValueError('Invalid fourth-push search flags')
        if h['learning']['mode'] != mode:
            raise ValueError('Wrong V68 control label')
        pool = [unrotated(f, mode, robot.BUDGET-k) for f in h['finalists']]
        result.append(dict(plan, horizon=dict(h, finalists=pool, learning=dict(h['learning'], mode=tag))))
    return result, tag


OMIT = dict(fork=('fork_cost_m',), reach=('reach_cost_m',),
            learn=('reach_cost_m', 'budget_cost_m', 'policy_cost_delta_m'))
SWITCHES = (*OMIT, 'network')


def switches(h, remaining, goal, mode):
    """Compare actual first commands with fixed-pool, single-intervention alternatives."""
    pool, pick = h['finalists'], h['selected']
    allowed = [j for j, f in enumerate(pool) if f['feasible']]

    def choose(terms):
        return min(allowed, key=lambda j: pool[j]['cost_m']-sum(pool[j][k] for k in terms), default=None)

    if choose(()) != pick:
        raise ValueError('Wrong minimum feasible command')
    if pick is None:
        return None
    changes = {name: pool[choose(terms)]['commands'][0] != pool[pick]['commands'][0]
               for name, terms in OMIT.items()}

    def fixed_cost(j):
        row = pool[j]
        cost = row['cost_m']-sum(row[k] for k in OMIT['learn'])
        if mode != 'nolearn' and remaining == 2 and row['body']:
            # The budget term also includes a hand-coded charge for moving an obstacle.
            # Preserve it to isolate the contribution of the three V67 network outputs.
            hit = (len(row['path']) == 2 and row['predicted_hit_mass'] >= .50
                   and np.linalg.norm(np.asarray(row['path'][-1][0][:2])-goal) <= .010)
            cost += .0009 if hit else .0045
        return cost

    alt = min(allowed, key=fixed_cost)
    changes['network'] = pool[alt]['commands'][0] != pool[pick]['commands'][0]
    return changes


def annotate(row, plans, mode, goal, archive, *, inferred):
    projected, tag = legacy(plans, mode)
    prior.annotate(row, projected, tag, goal, archive, inferred=inferred)
    if mode == 'v46':
        return
    from .search import staging
    with np.load(archive, allow_pickle=False) as z:
        origin = z['observed'][0]
    for s in row['searches']:
        plan = plans[s['stroke']]
        h = plan['horizon']
        s.update(fork=h['fork'], tested_children=h['tested_children'])
        if h['fork']:
            mu = np.clip((plan['estimated_friction']-.28)/.18, 0., 1.)
            for f in h['finalists']:
                copy = dict(f)
                charge = staging(copy, origin, goal, inferred, mu)
                if (copy['future_rays'] != f['future_rays']
                        or not np.isclose(f['fork_cost_m'], charge, rtol=0., atol=1.e-10)):
                    raise ValueError('Invalid approach cost or ray count')
        record = switches(h, robot.BUDGET-s['stroke'], goal, mode)
        if record is None:
            continue
        winner = h['finalists'][h['selected']]
        # Restore the V68 command costs before computing sensitivity to each term.
        s.update(switches=record, reach_changed=record['reach'], future_rays=winner.get('future_rays'))
        s['adjustments'].update(fork_cost_m=winner['fork_cost_m'], yaw_delta=winner['yaw_delta'])


def latency(rows, draws):
    """Resample complete layouts. Keep trials with no fifth search in the sampling frame."""
    times = [fifth(row) for row in rows]
    sampled = np.array([s['planning_ms'] if s else np.nan for s in times])[draws]
    ordered = np.sort(sampled, axis=1)
    n = np.isfinite(ordered).sum(axis=1)
    q = np.maximum(n-1, 0)*.95
    i = np.arange(len(draws))
    lo, hi = ordered[i, np.floor(q).astype(int)], ordered[i, np.ceil(q).astype(int)]
    return lo+(hi-lo)*(q % 1.)


def timing_interval(values):
    valid = values[np.isfinite(values)]
    return dict(valid_draws=len(valid), ci95=common._interval(valid) if len(valid) else None)


def sensitivity(rows, push=None):
    applied = [[s['switches'] for s in row['searches'] if s['queue_length']
                and (push is None or s['stroke'] == push-1)] for row in rows]
    return dict(decisions=sum(map(len, applied)),
                changed={k: sum(d[k] for group in applied for d in group) for k in SWITCHES},
                layouts_changed={k: sum(any(d[k] for d in group) for group in applied) for k in SWITCHES})


def study(cases, modes):
    result = prior.study(cases, modes)
    draws = indices(cases)
    samples = {}
    for mode in modes:
        rows = [c[mode] for c in cases]
        info = result[mode]
        samples[mode] = latency(rows, draws)
        time = info['work']['by_push']['5']
        time['interval_ms'] = timing_interval(samples[mode])
        if time['executed'] != info['terminal']['fifth']:
            raise ValueError('Wrong denominator for push five')
        if mode != 'v46':
            info['switches'] = dict(overall=sensitivity(rows),
                                    by_push={str(k): sensitivity(rows, k) for k in range(2, 6)})
    for a, b in combinations(modes, 2):
        left, right = [result[m]['work']['by_push']['5']['search']['p95_ms'] for m in (a, b)]
        change = None if left is None or right is None else left-right
        result['paired'][f'{a}_vs_{b}']['fifth_p95_ms'] = dict(
            improvement=change, **timing_interval(samples[a]-samples[b]))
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
                 rotation=robot.ROTATION)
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
                paired=primary['paired'], targets=targets(primary['full']),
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
