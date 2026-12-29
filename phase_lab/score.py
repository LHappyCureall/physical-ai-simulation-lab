"""Reconstruct the V140 paired study and physical controls at 240 Hz."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from focus_lab import score as previous
from pivot_lab import score as pivot136
from focus_lab.score_trace import load, measure, physical, sensing
from object_lab.observations import digest
from passage_lab import score as common
from pose_lab.arm_score import BOOTSTRAP, HZ, SEED
from pose_lab.audit import read
from stage_lab.score import scene
from unified_lab.arm_score import _scan

from . import robot, contact_data
from .score_protocol import (BASELINE, DESIGN, FAMILIES, PHASES, TEST, aggregate, decisions, phase,
                             pivot, targets, validate_trial, verify_cases, verify_schedule)


def select_servo(mode, k, p):
    # Keep the V136 comparison against V132 Fine for every active controller.
    if mode == 'v128':
        return pivot136.select_servo('v128', k, p)
    from .planner import select_servo as current
    return current(mode, k, p)


def annotate(z, row):
    """Attach phase-local readouts only after all decisions have been recorded."""
    origin = z['state'][0,:,:2].astype(float)
    for i, stroke in enumerate(row['strokes']):
        delta, peaks, event = contact_data.targets(z, i, origin)
        centers = z['state'][z['ticks'][i],:,:2].astype(float)*1000. + delta
        lo, hi = stroke['start'], stroke['end']
        phases = z['phase'][lo:hi]
        push = np.flatnonzero(phases == 2)
        lifting = np.flatnonzero(phases == 3)
        begin = lo + int(push[0])
        end = begin + len(push)
        raised = lo + int(lifting[-1]) + 1
        ticks = [begin+(i*len(push)+2)//3 for i in range(1,4)] + [raised, hi]
        np.testing.assert_allclose(centers, z['state'][ticks,:,:2].astype(float)*1000.,
                                   atol=1.e-9, rtol=0.)
        stroke.update(phase_ticks=[begin,end,raised], phase_actual=dict(zip(contact_data.STAGES, peaks.tolist(), strict=True)),
                      phase_event=event, centers_mm=centers.tolist())


def trial(folder, mode, index, layout, meta, scan):
    z, log = load(folder/f'{mode}-{index:03d}', (meta['split'], index, mode))
    plans = log['plans']
    physical(z, log, layout, meta, scan)
    row, transverse = measure(z, plans)
    annotate(z, row)
    row.update(sensing(z, log, scan, select_servo))
    if 'descent128' in plans[0] or any('descent128' in p and 'horizon' not in p for p in plans):
        raise ValueError('Unexpected descent model at the probe or a non-search stop')
    searches = [decisions(pivot136.decision(z, k, p, scan[2], transverse, row['strokes']))
                for k, p in enumerate(plans) if k and 'horizon' in p]
    row.update(searches=searches, actions=z['actions'].tolist(), status=log['status'],
               planning_ms=[p['planning_ms'] for p in plans], second=None,
               stop_reason=plans[-1].get('reason') if log['status'] == 'planner stop' else None)
    validate_trial(row, mode)
    return row


def study(cases, modes):
    data = previous.study(cases, modes)
    data['pivot'] = pivot(cases, modes)
    data['phase'] = phase(cases, modes)
    return data


def assets():
    return dict(pivot136.assets(), spin_sha256=digest(robot.SPIN), spin135_sha256=digest(robot.SPIN135),
                contact_sha256=digest(robot.CONTACT), risk_sha256=digest(robot.RISK),
                safe_sha256=digest(robot.SAFE))


def evaluate(src, block, split, *, partial=False):
    src = Path(src)
    if block == 'smoke' and not partial:
        raise ValueError('Use --partial to inspect a development subset')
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
                    phases=list(PHASES), stroke_budget=robot.BUDGET, recordings=stems, hz=HZ, shared_probe=True,
                    servo_hz=15, servo_fast_hz=30, servo_low_hz=7.5, renders=6, **assets())
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError('Wrong V140 manifest '+key)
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
    groups = {s:evaluate(Path(root)/block/s, block, s) for s in families}
    cases = [r for group in groups.values() for r in group.pop('cases')]
    result = dict(**study(cases, modes), cases=cases, cohorts=groups, stroke_budget=robot.BUDGET)
    verify_cases(result, block)
    return result


def independent():
    counts = robot.independence()
    if counts['v140'] != 120 or counts['v140_gate'] != 12:
        raise ValueError('Unexpected independent counts')
    return counts


def summarize(studies):
    main = studies['paired']
    rows = [r[m] for b in TEST for r in studies[b]['cases'] for m in DESIGN[b][2]]
    probes = [c['full']['probe']['sha256'] for b in TEST for c in studies[b]['cases']]
    if len(set(probes)) != len(probes):
        raise ValueError('Shared probe across independent panels')
    return dict(layouts=main['layouts'], ablation_layouts=studies['ablate']['layouts'],
                bootstrap=BOOTSTRAP, seed=SEED, **{m: main[m] for m in BASELINE}, paired=main['paired'],
                pivot=main['pivot'], ablation_pivot=studies['ablate']['pivot'],
                phase=main['phase'], ablation_phase=studies['ablate']['phase'],
                focus=main['focus'], ablation_focus=studies['ablate']['focus'],
                targets=targets(main['full'], main['v136']), all_runs=aggregate(rows), unique_layouts=independent(),
                scenes={s:g['scene'] for s, g in main['cohorts'].items()})


def audit(root, *, publish=False):
    return common.audit(root, publish=publish, evaluate_both=evaluate_both, summarize=summarize,
                        independence=independent)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--block', choices=(*DESIGN, 'smoke'))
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
    print(json.dumps({k:v for k, v in result.items() if k not in ('cases', 'cohorts')}, allow_nan=False))
