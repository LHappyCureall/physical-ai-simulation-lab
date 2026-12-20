"""Score V56 placement and the last-push recovery rate on independent layouts."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from continual_lab import robot as continual, score as previous
from passage_lab import score as common, servo
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import read
from refine_lab.score_metrics import indices
from return_lab import score as prior
from unified_lab.arm_score import _scan, _scan_errors
from . import robot, score_terminal as late


def _scene(inferred, block, split):
    """Check the physical footprints without passing the catalog to the planner."""
    _, _, friction, ids = robot.protocol(block)[1][split]
    reference = robot.arm_layout(split, block)
    shape = _scan_errors(inferred, reference)
    if (len(inferred) != 3 or shape['inferred_tiles'] != shape['reference_tiles']
            or max(shape['hausdorff_mm']) > 1.e-4):
        raise ValueError(f'Wrong RGB-D footprint in {block}/{split}')
    return dict(target_friction=friction, catalog=list(ids), **shape)


def _options(h, mode, remaining):
    """The full sensor replay checks the network choice and complete score."""
    if mode == 'v46':
        if any('onset_cost_m' in f for f in h['finalists']):
            raise ValueError('Unexpected onset cost on the frozen baseline')
        return
    joint = remaining == 2 and mode != 'noback'
    if h['learning']['joint'] is not joint:
        raise ValueError('Invalid joint planning flag')
    active = remaining <= 2 and mode != 'noback'
    if any((k in h) != active for k in ('predecessors', 'expanded_parents')):
        raise ValueError('Unexpected terminal tree')
    if active:
        if (h['cap'] != remaining or min(h['predecessors'], h['expanded_parents']) < 0
                or bool(h['expanded_parents']) != (h['h'] == 2)
                or (not joint and h['predecessors'])):
            raise ValueError('Inconsistent terminal tree')
    for f in h['finalists']:
        if active != ('backward_mm' in f) or (active and not np.isfinite(f['backward_mm'])):
            raise ValueError('Inconsistent terminal cost')
        cost = f['onset_cost_m']
        expected = 0.
        if f['body'] == 0 and mode != 'noonset':
            peak = max(lane[0] for lane in f['raw_peaks_mm'])
            scale = .001 + .006*min(1., max(0., (peak-6.)/12.))
            expected = scale*(f['event_p'][2]+.38*f['event_p'][1])
        if not np.isclose(cost, expected, atol=1.e-10, rtol=0.):
            raise ValueError('Invalid contact onset cost')


def annotate(row, plans, mode, goal, archive):
    previous._annotate(row, plans, mode, goal, archive, event_prior=None)
    for s in row['searches']:
        h = plans[s['stroke']]['horizon']
        _options(h, mode, robot.BUDGET-s['stroke'])
        if mode != 'v46':
            s['joint'] = h['learning']['joint']
            if s['joint']:
                s.update(predecessors=h['predecessors'], expanded_parents=h['expanded_parents'])
            if h['selected'] is not None:
                s['onset_cost_mm'] = 1000*h['finalists'][h['selected']]['onset_cost_m']


def study(cases, modes):
    out = previous.study(cases, modes)
    draws = indices(cases)
    for m in modes:
        rows = [c[m] for c in cases]
        info = out[m]
        info['terminal'] = late.summary(rows)
        if m != 'v46':
            info['onset'] = late.onset(rows, info['same_action'], draws)
            joint = [s for r in rows for s in r['searches'] if s['joint']]
            info['learning'].update(joint_searches=len(joint),
                                    with_predecessors=sum(s['predecessors'] > 0 for s in joint),
                                    with_second_layer=sum(s['expanded_parents'] > 0 for s in joint),
                                    chose_two_commands=sum(s['queue_length'] == 2 for s in joint))
    for a, b in combinations(modes, 2):
        pair = out['paired'][f'{a}_vs_{b}']
        pair['terminal'] = late.comparison(cases, a, b, draws)
        change = pair['terminal']['changes']
        net = change['through_four']['count']+change['recovered']['count']-change['lost']['count']
        if net != pair['gained']-pair['lost']:
            raise ValueError('Last-push decomposition disagrees with paired outcomes')
    return out


def evaluate(src, block, split, *, partial=False):
    src = Path(src)
    extra = dict(policy=robot.POLICY, onset=robot.ONSET, v51=continual.MODEL)
    cases, modes, seed = common.collect(src, block, split, partial=partial, bench=robot,
                                       select=servo.select, extra=extra, annotate=annotate)
    scan = _scan(src/'scan.npz', read(src/'manifest.json')['scan_sha256'])
    return dict(**study(cases, modes), seed=seed, cases=cases, scene=_scene(scan[2], block, split))


def evaluate_both(root, block):
    return common.evaluate_both(root, block, evaluate=evaluate, study=study, bench=robot)


def summarize(studies):
    paired = studies['paired']
    total = common.telemetry(studies, robot)
    rows = [c[m] for b in robot.BLOCKS for c in studies[b]['cases'] for m in robot.protocol(b)[0]]
    prior._deadline(total['search'], [s['planning_ms'] for r in rows for s in r['searches']])
    prior._deadline(total['all_calls'], [t for r in rows for t in r['planning_ms']])
    return dict(layouts=paired['layouts'], ablation_layouts=studies['ablate']['layouts'],
                bootstrap=BOOTSTRAP, seed=SEED, v46=paired['v46'], full=paired['full'],
                paired=paired['paired'], targets=prior._targets(paired['full']),
                all_runs=total, unique_layouts=robot.independence(),
                scenes={k: g['scene'] for k, g in paired['cohorts'].items()})


def audit(root, *, publish=False):
    return common.audit(root, publish=publish, evaluate_both=evaluate_both,
                        summarize=summarize, independence=robot.independence)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--block', choices=(*robot.BLOCKS, *robot.QUALIFY))
    cli.add_argument('--split', choices=('low', 'high'))
    cli.add_argument('--partial', action='store_true')
    args = cli.parse_args()
    if (args.publish and args.block) or (args.split and not args.block) or (args.partial and not args.split):
        cli.error('Use --block [--split NAME [--partial]] for inspection or --publish for a full run')
    if args.split:
        src = args.root if (args.root/'manifest.json').exists() else args.root/args.block/args.split
        result = evaluate(src, args.block, args.split, partial=args.partial)
    elif args.block:
        result = evaluate_both(args.root, args.block)
    else:
        result = audit(args.root, publish=args.publish)
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, indent=2, allow_nan=False))
