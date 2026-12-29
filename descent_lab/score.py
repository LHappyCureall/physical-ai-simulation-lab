"""Audit V128 executed actions, aborted descents and complete paired results."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from cycle_lab.score import latency
from horizon_lab.score import _review
from object_lab.observations import digest
from passage_lab import score as common
from pose_lab.arm_score import BOOTSTRAP, HZ, SEED
from pose_lab.audit import read
from reach_lab.robot import references
from refine_lab.score_metrics import indices, paired, step_error
from sequence_lab.score import _solver
from stage_lab.score import scene
from unified_lab.arm_score import _scan

from . import robot
from .score_protocol import (BASELINE, DESIGN, FAMILIES, PHASES, TEST, aggregate, alternatives, targets,
                             validate_trial, verify_cases, verify_schedule)
from .score_trace import load, measure, physical, sensing


def shortlist(plan, k, pose, layout):
    """Validate the five material hypotheses before the additional approach veto."""
    h = plan['horizon']
    stats = _solver(h['solver'])
    if plan['evaluated']*60 != stats['ticks']:
        raise ValueError('Incorrect physical solver count')
    pool = h['finalists']
    safe = [i for i, f in enumerate(pool) if f['feasible']]
    winner = min(safe, key=lambda i: pool[i]['cost_m'], default=None)
    # The inherited check expects the cheapest feasible queue to execute.
    # Apply it to the pre-descent shortlist only. Check the dispatched action separately.
    shadow = dict(plan, horizon=dict(h, selected=winner), commands=[])
    if winner is not None:
        f = pool[winner]
        shadow.update(commands=f['commands'], predicted=f['path'], cost_m=f['cost_m'])
        shadow['horizon'].update({key: f[key] for key in ('body', 'q', 'risk', 'peak_mm')})
    allowed = _review(shadow, 'full', robot.BUDGET-k, pose, layout, shared=True)
    chosen = h['selected']
    if chosen is not None:
        if (chosen not in safe or plan['commands'] != pool[chosen]['commands']
                or plan['predicted'] != pool[chosen]['path'] or h['body'] != pool[chosen]['body']):
            raise ValueError('Issued an unverified trajectory')
    elif plan['commands']:
        raise ValueError('Inconsistent dispatch')
    d = plan.get('descent128')
    if d:
        if any((q is not None) != bool(f['feasible']) for f, q in zip(pool, d['rows'], strict=True)):
            raise ValueError('Descent mask does not match the physical shortlist')
    elif winner != chosen:
        raise ValueError('Unexpected change to the V124 selection')
    return allowed


def decision(z, k, p, layout, transverse, strokes):
    h = p['horizon']
    allowed = shortlist(p, k, z['observed'][k], layout)
    review = [dict(body=f['body'], first=f['commands'][0], feasible=f['feasible'],
                   peak_mm=f['peak_mm'], cost_m=f['cost_m'], depth=len(f['commands']),
                   prior_m=h['tandem']['rows'][i]['total_m'] if p.get('descent128') and f['feasible'] else None,
                   learn_m=f.get('learn128', {}).get('fee_m', 0.)) for i, f in enumerate(h['finalists'])]
    item = dict(stroke=k, stage=h['stage'], requested_hz=p['requested_hz'],
                body=h['body'], route=h['route'], planning_ms=p['planning_ms'],
                queue_length=len(p['commands']), selected_index=h['selected'],
                verified=len(review), allowed=allowed, review=review, solver=h['solver'],
                predicted_peak_mm=h['peak_mm'], angular=h.get('warning'),
                descent128=p.get('descent128'), issued=None)
    item['alternatives'] = alternatives(item)
    if p['commands']:
        s = strokes[k]
        item.update(issued=p['commands'][0], measured_peak_mm=s['peak_mm'],
                    pair_contact=s['pair_contact'], consecutive=s['pair_contact'] and strokes[k-1]['pair_contact'],
                    **step_error(np.asarray(p['predicted'][0]), z['state'][z['ticks'][k+1]], transverse))
    return item


def trial(folder, mode, index, layout, meta, scan):
    from .planner import select_servo
    z, log = load(folder/f'{mode}-{index:03d}', (meta['split'], index, mode))
    plans = log['plans']
    physical(z, log, layout, meta, scan)
    row, transverse = measure(z, plans)
    row.update(sensing(z, log, scan, select_servo))
    if 'descent128' in plans[0] or any('descent128' in p and 'horizon' not in p for p in plans):
        raise ValueError('Unexpected descent model at the common probe or a non-search stop')
    searches = [decision(z, k, p, scan[2], transverse, row['strokes'])
                for k, p in enumerate(plans) if k and 'horizon' in p]
    row.update(searches=searches, actions=z['actions'].tolist(), status=log['status'],
               planning_ms=[p['planning_ms'] for p in plans], second=None,
               stop_reason=plans[-1].get('reason') if log['status'] == 'planner stop' else None)
    validate_trial(row, mode)
    return row


def study(cases, modes):
    """Resample whole trajectories within each layout family, sharing draws across arms."""
    if not cases or not modes:
        raise ValueError('Empty paired study')
    out = dict(layouts=len(cases), paired={})
    draws = indices(cases)
    samples = {}
    for m in modes:
        rows = [c[m] for c in cases]
        out[m] = aggregate(rows)
        samples[m] = latency(rows, draws)
        out[m]['all_calls']['p95_ci95_ms'] = common._interval(samples[m])
    for a, b in combinations(modes, 2):
        contrast = paired(cases, a, b, draws)
        contrast['all_calls_p95_ms'] = dict(improvement=out[a]['all_calls']['p95_ms']-out[b]['all_calls']['p95_ms'],
                                           ci95=common._interval(samples[a]-samples[b]))
        out['paired'][a+'_vs_'+b] = contrast
    return out


def assets():
    labels = ('model', 'prior', 'event', 'uniform', 'hard', 'viability', 'policy', 'world', 'frozen',
              'seed', 'second', 'control', 'basegen', 'lift', 'value', 'tip', 'early', 'regress', 'sweep')
    paths = {k: getattr(robot, k.upper()) for k in labels}
    paths.update(reach_model=robot.REACH, learned=robot.LEARN)
    return {**references(robot.PRIOR), **{k+'_sha256': digest(p) for k, p in paths.items()}}


def evaluate(src, block, split, *, partial=False):
    src = Path(src)
    families, modes, generate = verify_schedule(robot, block)
    if split not in families or (src/'failed.txt').exists() or (src/'complete.txt').read_text().strip() != 'OK':
        raise ValueError('Incomplete simulation split')
    meta = read(src/'manifest.json')
    layouts = list(generate(split))
    if partial:
        subset = tuple(meta['modes'])
        if not subset or not set(subset) <= set(modes) or len(set(subset)) != len(subset):
            raise ValueError('Invalid partial roster')
        modes = subset
        layouts = layouts[:len(meta['recordings'])//len(modes)]
    stems = [f'{m}-{i:03d}' for i in range(len(layouts)) for m in modes]
    expected = dict(block=block, split=split, modes=list(modes), seed=robot.protocol(block)[1][split][0],
                    phases=list(PHASES), stroke_budget=robot.BUDGET, recordings=stems, hz=HZ,
                    servo_hz=15, servo_fast_hz=30, servo_low_hz=7.5, renders=6, **assets())
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError('Wrong V128 manifest '+key)
    for ext, required in (('json', 'manifest'), ('npz', 'scan')):
        if not stems or {f.stem for f in src.glob('*.'+ext)} != {required, *stems}:
            raise ValueError('Missing or extra simulation recording')
    scan = _scan(src/'scan.npz', meta['scan_sha256'])
    cases = []
    for i, layout in enumerate(layouts):
        row = dict(block=block, split=split, case=i)
        for m in modes:
            row[m] = trial(src, m, i, layout, meta, scan)
        cases.append(row)
    return dict(**study(cases, modes), seed=meta['seed'], cases=cases,
                scene=scene(scan[2], block, split, bench=robot))


def evaluate_both(root, block):
    families, modes, _ = verify_schedule(robot, block)
    groups = {s: evaluate(Path(root)/block/s, block, s) for s in families}
    cases = [r for group in groups.values() for r in group.pop('cases')]
    result = dict(**study(cases, modes), cases=cases, cohorts=groups, stroke_budget=robot.BUDGET)
    verify_cases(result, block)
    return result


def independent():
    counts = robot.independence()
    if counts['v128'] != 120 or counts['v128_gate'] != 12:
        raise ValueError('Unexpected independent counts')
    return counts


def summarize(studies):
    main = studies['paired']
    rows = [r[m] for b in TEST for r in studies[b]['cases'] for m in DESIGN[b][2]]
    return dict(layouts=main['layouts'], ablation_layouts=studies['ablate']['layouts'],
                bootstrap=BOOTSTRAP, seed=SEED, **{m: main[m] for m in BASELINE}, paired=main['paired'],
                targets=targets(main['full'], main['v124']), all_runs=aggregate(rows), unique_layouts=independent(),
                scenes={s: g['scene'] for s, g in main['cohorts'].items()})


def audit(root, *, publish=False):
    return common.audit(root, publish=publish, evaluate_both=evaluate_both, summarize=summarize,
                        independence=independent)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--block', choices=DESIGN)
    cli.add_argument('--split', choices=FAMILIES)
    cli.add_argument('--partial', action='store_true')
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    if (args.publish and args.block) or (args.split and not args.block) or (args.partial and not args.split):
        cli.error('Use --block [--split NAME [--partial]] to inspect, or --publish for all panels')
    if args.split:
        src = args.root if (args.root/'manifest.json').exists() else args.root/args.block/args.split
        result = evaluate(src, args.block, args.split, partial=args.partial)
    elif args.block:
        result = evaluate_both(args.root, args.block)
    else:
        result = audit(args.root, publish=args.publish)
    print(json.dumps({k: v for k, v in result.items() if k not in ('cases', 'cohorts')}, allow_nan=False))
