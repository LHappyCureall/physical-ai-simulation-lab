"""Audit V76 contact access, search budgets and all recorded Franka decisions."""
from argparse import ArgumentParser
from functools import partial as bind
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from budget_lab import score_metrics as metrics
from continual_lab import robot as v51
from cycle_lab import library, score as cycle
from passage_lab import score as common, servo
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import read
from reach_lab import contact
from refine_lab.score_metrics import timing
from unified_lab.arm_score import _scan, _scan_errors
from . import backward, robot
from .score_protocol import (DESIGN, FAMILIES, FIXED, LEVELS, TEST, last_push, post_probe_contacts,
                             shared_pending, staging,
                             targets, verify_cases, verify_schedule)


def validate(h, k, mode):
    """A backward pass is only active before pushes three and four."""
    if mode == 'v46':
        if (set(h) & {'budget_level', 'backward', 'staging_rays', 'move_rays'}
                or any(set(f) & {'stage_cost_m', 'lanes'} for f in h['finalists'])):
            raise ValueError('The V46 baseline contains a staging intervention')
        return
    active = k in (2, 3) and mode != 'noback'
    level = h['budget_level']
    if (level not in LEVELS or (level == 'fixed') != (mode == FIXED)
            or h['backward'] is not active):
        raise ValueError('Budget or backward control disagrees with the requested intervention')
    counts = [h['staging_rays'], h['move_rays'], h['generated']]
    if (not all(type(v) is int and v >= 0 for v in counts) or counts[0] > 12 or counts[1] > 10
            or sum(counts) > h['screened'] or (not active and any(counts[:2]))):
        raise ValueError('Invalid proposal accounting')
    for f in h['finalists']:
        lanes, cost = f['lanes'], f['stage_cost_m']
        if (type(lanes) is not int or not 0 <= lanes <= 35 or not np.isfinite(cost)
                or abs(cost) > .025000001 or (not active and (lanes or cost))):
            raise ValueError('Invalid next-contact count or staging cost')


def project(plans, mode):
    """Remove only the stage charge for the inherited cost decomposition."""
    result = []
    for k, plan in enumerate(plans):
        h = plan.get('horizon')
        if h is not None:
            validate(h, k, mode)
            if mode != 'v46':
                pool = [dict(f, cost_m=f['cost_m']-f['stage_cost_m']) for f in h['finalists']]
                plan = dict(plan, horizon=dict(h, finalists=pool))
        result.append(plan)
    return cycle.legacy(result, mode)


def expected_budget(state, goal, mu, remaining, mode):
    if mode == FIXED:
        return 'fixed'
    distance = np.linalg.norm(state[0, :2]-goal)
    occupied = np.linalg.norm(state[1:, :2]-goal, axis=1).min() < .082
    hard = occupied or mu > .37 or distance > .045
    if remaining <= 2 and hard:
        return 'deep'
    return 'light' if remaining == 4 or (distance < .027 and not hard) else 'normal'


def matches(h, proposals, labels, group):
    """Require both the same intended body and exact command equality."""
    if len(proposals) != h[group+'_rays'] or len(labels) != len(proposals):
        raise ValueError('Wrong number of '+group+' proposals')
    indices = [i for i, f in enumerate(h['finalists'])
               if any(f['body'] == j and np.array_equal(f['commands'][0], cmd)
                      for j, cmd in zip(labels, proposals))]
    return {group+'_reviewed':bool(indices),
            group+'_feasible':any(h['finalists'][i]['feasible'] for i in indices),
            group+'_selected':h['selected'] in indices}


def access(s, h, observed, goal, inferred):
    """Regenerate the two proposal families and check all reviewed continuations."""
    k = s['stroke']
    remaining = robot.BUDGET-k
    frame = contact.frame(observed[k], inferred)
    via, aside, labels = backward.propose(observed[k], observed[0], goal, frame, inferred, remaining)
    s.update(matches(h, via, [0]*len(via), 'staging'))
    s.update(matches(h, aside, labels, 'move'))
    for row in h['finalists']:
        lanes, fee = backward.charge(row, observed[0], goal, inferred, remaining)
        if lanes != row['lanes'] or abs(fee-row['stage_cost_m']) > 1.e-10:
            raise ValueError('Next contact or staging fee disagrees with the forecast')
    if s['queue_length']:
        # The second observation is diagnostic only. No later frame enters the forecast.
        s['observed_lanes'] = (backward.lanes(observed[k+1], goal, inferred)
                               if len(observed) > k+1 and np.isfinite(observed[k+1]).all() else None)


def contact_history(ticks, phase, paddle):
    """Read every actual push after the opening stroke at 240 Hz."""
    result = []
    for a, b in zip(ticks[1:-1], ticks[2:]):
        impulse = paddle[a:b].astype(float)
        step = phase[a:b]
        descent = impulse[step == 1]
        result.append(dict(early=bool((impulse[step < 2] > 1.e-7).any()),
                           descent=bool((descent > 1.e-7).any()),
                           neighbor=bool((descent[:, 1:] > 1.e-7).any()),
                           descent_ns=float(descent.sum())))
    return result


def annotate(row, plans, mode, goal, archive, *, inferred, bank, projector=project, fee=cycle.world_fee):
    # Keep the full scores for validating the minimum and every fixed-pool comparison.
    cycle.annotate(row, plans, mode, goal, archive, inferred=inferred, bank=bank, project=projector, fee=fee)
    with np.load(archive, allow_pickle=False) as z:
        row['post_probe'] = contact_history(z['ticks'], z['phase'], z['paddle'])
        if mode == 'v46':
            return
        observed = z['observed']
    for s in row['searches']:
        k = s['stroke']
        plan = plans[k]
        h = plan['horizon']
        level = expected_budget(observed[k], goal, plan['estimated_friction'], robot.BUDGET-k, mode)
        if h['budget_level'] != level:
            raise ValueError('Planning budget disagrees with RGB-D geometry or material estimate')
        s.update({key: h[key] for key in ('budget_level', 'backward', 'staging_rays', 'move_rays')})
        if s['backward']:
            access(s, h, observed, goal, inferred)
        if not s['queue_length']:
            continue
        chosen = h['finalists'][h['selected']]
        alternative = min((r for r in h['finalists'] if r['feasible']),
                          key=lambda r: r['cost_m']-r['stage_cost_m'])
        s.update(selected_lanes=chosen['lanes'], selected_body=chosen['body'],
                 stage_changed=chosen['commands'][0] != alternative['commands'][0])
        s['adjustments'].update(stage_cost_m=chosen['stage_cost_m'])


def study(cases, modes):
    result = cycle.study(cases, modes)
    for mode in modes:
        info = result[mode]
        rows = [c[mode] for c in cases]
        info['last_push'] = last_push(rows)
        info['post_probe_contacts'] = post_probe_contacts(rows)
        if mode == 'v46':
            continue
        searches = [s for row in rows for s in row['searches']]
        info['staging'] = dict(overall=staging(searches), by_push={
            str(k+1): staging([s for s in searches if s['stroke'] == k]) for k in range(1, 5)})
        info['budgets'] = {}
        for level in LEVELS:
            times = [s['planning_ms'] for s in searches if s['budget_level'] == level]
            record = timing(times)
            metrics.deadline(record, times)
            info['budgets'][level] = record
    for a, b in combinations(modes, 2):
        result['paired'][f'{a}_vs_{b}']['both_pending'] = shared_pending(cases, a, b)
    return result


def scene(inferred, block, split, *, bench=robot):
    _, _, friction, ids = bench.protocol(block)[1][split]
    stats = _scan_errors(inferred, bench.arm_layout(split, block))
    if (len(inferred) != 3 or stats['inferred_tiles'] != stats['reference_tiles']
            or not np.all(np.asarray(stats['hausdorff_mm']) <= 1.e-4)):
        raise ValueError(f'Unexpected footprint in {block}/{split}')
    return dict(target_friction=friction, footprint_ids=list(ids), **stats)


def evaluate(src, block, split, *, partial=False, bench=robot, schedule=verify_schedule,
             annotator=annotate, aggregate=study, assets=None):
    if split not in schedule(bench, block)[0]:
        raise ValueError('Scene outside requested block')
    src = Path(src)
    extra = dict(policy=bench.POLICY, onset=bench.ONSET, v51=v51.MODEL,
                 terminal=bench.TERMINAL, budget=bench.PREVIOUS, seed=bench.SEED,
                 world=bench.WORLD, library=bench.LIBRARY, **(assets or {}))
    inferred = _scan(src/'scan.npz', read(src/'manifest.json')['scan_sha256'])[2]
    cases, modes, seed = common.collect(src, block, split, partial=partial, bench=bench,
        select=servo.select, extra=extra, annotate=bind(annotator, inferred=inferred, bank=library.load()))
    return dict(**aggregate(cases, modes), seed=seed, cases=cases,
                scene=scene(inferred, block, split, bench=bench))


def evaluate_both(root, block):
    """The qualification API keeps its name. Test blocks always require four groups."""
    families, modes, _ = verify_schedule(robot, block)
    groups = {s: evaluate(Path(root)/block/s, block, s) for s in families}
    cases = [row for group in groups.values() for row in group.pop('cases')]
    result = dict(**study(cases, modes), cases=cases, cohorts=groups, stroke_budget=robot.BUDGET)
    verify_cases(result, block)
    return result


def summarize(studies, *, bench=robot, design=DESIGN):
    primary = studies['paired']
    total = common.telemetry(studies, bench)
    rows = [c[m] for block in TEST for c in studies[block]['cases'] for m in design[block][2]]
    metrics.timings(total, rows)
    total['call_types'] = cycle.partition(rows)
    return dict(layouts=primary['layouts'], ablation_layouts=studies['ablate']['layouts'],
                bootstrap=BOOTSTRAP, seed=SEED, v46=primary['v46'], full=primary['full'],
                paired=primary['paired'], targets=targets(primary['full']),
                impulse_review=primary['impulse_review'],
                all_runs=total, unique_layouts=bench.independence(),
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
