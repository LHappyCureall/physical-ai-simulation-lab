"""Audit paired V60 placement, search costs and underpush across four scene families."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from continual_lab import robot as v51, score as logged
from passage_lab import score as common, servo
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import read
from refine_lab.score_metrics import indices
from terminal_lab import score as terminal
from unified_lab.arm_score import _scan, _scan_errors
from . import robot, score_metrics as metrics
from .score_protocol import DESIGN, FAMILIES, TEST, verify_cases, verify_schedule

COSTS = ('pose_cost_m', 'onset_cost_m', 'budget_cost_m', 'policy_cost_delta_m', 'underpush_cost_m')


def scene(inferred, block, split):
    _, _, friction, ids = robot.protocol(block)[1][split]
    stats = _scan_errors(inferred, robot.arm_layout(split, block))
    if (len(inferred) != 3 or stats['inferred_tiles'] != stats['reference_tiles']
            or not np.all(np.asarray(stats['hausdorff_mm']) <= 1.e-4)):
        raise ValueError(f'RGB-D shape does not match {block}/{split}')
    return dict(target_friction=friction, footprint_ids=list(ids), **stats)


def options(h, mode, remaining):
    candidates = h['finalists']
    if mode == 'v46':
        if 'learning' in h or any('budget_cost_m' in c for c in candidates):
            raise ValueError('V46 must remain frozen')
        return
    labels = h['learning']
    if h['compact'] is not (mode != 'nospeed'):
        raise ValueError('Search speed ablation mismatch')
    if labels['joint'] is not (remaining == 2):
        raise ValueError('Wrong two-push horizon')
    if remaining <= 2:
        if (h['cap'] != remaining or min(h['predecessors'], h['expanded_parents']) < 0
                or bool(h['expanded_parents']) != (h['h'] == 2)):
            raise ValueError('Inconsistent terminal tree')
    expected = np.zeros(len(candidates))
    if h['selected'] is not None:
        expected[h['selected']] = 1.
    if not np.array_equal(labels['behavior_p'], expected):
        raise ValueError('Evaluation must execute the deterministic winner')
    prior = labels['prior_pick']
    if ((prior is None) != (h['selected'] is None) or
            (prior is not None and (type(prior) is not int or not 0 <= prior < len(candidates)
                                    or not candidates[prior]['feasible']))):
        raise ValueError('Invalid preliminary winner')
    for item in candidates:
        if not all(np.isfinite(item[k]) for k in ('value', 'logit', *COSTS)):
            raise ValueError('Invalid learned score or physical cost')
        total = item['base_cost_m'] + sum(item[k] for k in COSTS)
        if (not np.isclose(total, item['cost_m'], rtol=0., atol=1.e-10)
                or item['underpush_cost_m'] < 0. or (remaining > 2 and item['underpush_cost_m'] != 0.)):
            raise ValueError('Inconsistent cost decomposition')
        if ((mode == 'nobudget' and item['budget_cost_m'] != 0.)
                or (mode == 'nopolicy' and item['policy_cost_delta_m'] != 0.)):
            raise ValueError('Ablated cost must stay zero on every finalist')


def annotate(row, plans, mode, goal, archive):
    logged._annotate(row, plans, mode, goal, archive, event_prior=None)
    for s in row['searches']:
        h = plans[s['stroke']]['horizon']
        options(h, mode, robot.BUDGET-s['stroke'])
        s['proposed'] = sum(level['proposed'] for level in h['levels'])
        if mode == 'v46':
            continue
        s['joint'] = h['learning']['joint']
        if s['joint']:
            s.update(predecessors=h['predecessors'], expanded_parents=h['expanded_parents'])
        if h['selected'] is not None:
            win = h['finalists'][h['selected']]
            first = h['finalists'][h['learning']['prior_pick']]['commands'][0]
            s['changed_after_response'] = win['commands'][0] != first
            s['adjustments'] = {k: win[k] for k in ('value', 'logit', *COSTS)}


def study(cases, modes):
    # The inherited statistics stratify by the distinct split labels actually present.
    report = terminal.study(cases, modes)
    draws = indices(cases)
    for mode in modes:
        rows = [c[mode] for c in cases]
        metrics.timings(report[mode], rows)
        metrics.progress(report[mode], rows)
        if mode != 'v46':
            selected = [s for r in rows for s in r['searches'] if s['queue_length']]
            report[mode]['learning']['changed_after_response'] = sum(s['changed_after_response'] for s in selected)
    for a, b in combinations(modes, 2):
        pair = report['paired'][f'{a}_vs_{b}']
        progress = pair['progress'] = metrics.paired(cases, a, b, draws)
        net = sum(progress[k]['difference'] for k in ('through_three', 'fourth_net', 'fifth_net'))
        if not np.isclose(net, pair['success']['improvement'], atol=1.e-12, rtol=0.):
            raise ValueError('Changes at the last two pushes disagree with the final result')
    return report


def evaluate(src, block, split, *, partial=False):
    if split not in verify_schedule(robot, block)[0]:
        raise ValueError('Scene outside requested block')
    src = Path(src)
    extra = dict(policy=robot.POLICY, onset=robot.ONSET, v51=v51.MODEL,
                 terminal=robot.TERMINAL, seed=robot.SEED)
    cases, modes, seed = common.collect(src, block, split, partial=partial, bench=robot,
                                       select=servo.select, extra=extra, annotate=annotate)
    inferred = _scan(src/'scan.npz', read(src/'manifest.json')['scan_sha256'])[2]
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
