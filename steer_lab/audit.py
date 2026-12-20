"""Audit V44 independently. This pilot is excluded from V42's main comparison."""
from argparse import ArgumentParser
from pathlib import Path

from fidelity_lab.native import Verifier
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from reach_lab.robot import V33_WEIGHTS, references
from refine_lab import replay, score
from refine_lab.robot import protocol as v42_protocol
from horizon_lab.robot import protocol as v40_protocol
from unified_lab.arm_score import _scan
from . import planner, servo
from .robot import BUDGET, EVENT, HARD, MODEL, PRIOR, UNIFORM, protocol


def key(row):
    state, goal, _ = row
    return tuple(state[:, :2].ravel().round(7))+tuple(goal.round(7))


def sources(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted((root/'pilot').glob('*/*'))
            if p.suffix in ('.json', '.npz')}


def evaluate(root, models):
    modes, splits, source = protocol('pilot')
    prior = {key(row) for make, blocks in ((v40_protocol, ('paired','holdout','reserve')),
                                           (v42_protocol, ('paired','ablate')))
             for block in blocks for split in ('low', 'high') for row in make(block)[2](split)}
    seen, cases = set(), []
    checks = dict(model_sha256=digest(MODEL), prior_sha256=digest(PRIOR),
                  hard_sha256=digest(HARD), event_sha256=digest(EVENT),
                  uniform_sha256=digest(UNIFORM), **references(PRIOR))
    records = dict(plans=0, updates=0)
    rates = {m: {'7.5': 0, '15.0': 0} for m in modes}
    for split in ('low', 'high'):
        folder = root/'pilot'/split
        meta = read(folder/'manifest.json')
        layouts = source(split)
        names = [f'{m}-{i:03d}' for i in range(len(layouts)) for m in modes]
        expected = dict(**checks, block='pilot', split=split, modes=list(modes), hz=240,
                        servo_hz=15, servo_low_hz=7.5, seed=splits[split][0], recordings=names,
                        stroke_budget=BUDGET, renders=6)
        if any(meta[k] != v for k, v in expected.items()):
            raise ValueError('Protocol, checkpoint or scheduled reset mismatch')
        scan = _scan(folder/'scan.npz', meta['scan_sha256'])
        for i, layout in enumerate(layouts):
            if key(layout) in prior or key(layout) in seen:
                raise ValueError('Duplicate or previously used layout')
            seen.add(key(layout))
            case = dict(case=i, split=split, block='pilot')
            for mode in modes:
                stem = f'{mode}-{i:03d}'
                row = score._trial(folder, meta, i, mode, layout, scan, select_servo=servo.select)
                n, f = replay.episode(folder, stem, models, scan, controller=planner,
                                      select_servo=servo.select)
                records['plans'] += n
                records['updates'] += f
                for decision in read(folder/(stem+'.json'))['plans']:
                    if decision['requested_hz']:
                        rates[mode][str(decision['requested_hz'])] += 1
                case[mode] = row
            cases.append(case)
        print(f'{split} passed', flush=True)
    data = score._study(cases, modes)
    for m in modes:
        # Remove constant-cadence fields inherited from the V42 summary.
        sensing = data[m]['servo']
        sensing.pop('nominal_hz', None)
        sensing.pop('updates_over_period', None)
        sensing['requested_by_stroke_hz'] = rates[m]
        if sum(rates[m].values()) != sensing['sampled_strokes']:
            raise ValueError('Missing visual servo samples')
    return dict(**data, replay=records, cases=cases)


def audit(root, publish=False, workers=3):
    dst = root/'scores/pilot.json'
    if publish and dst.exists():
        raise FileExistsError(dst)
    before = sources(root)
    models = planner.load_models()
    models[2]['engine'] = Verifier(V33_WEIGHTS, workers=workers)
    try:
        summary = evaluate(root, models)
    finally:
        models[2]['engine'].close()
    if sources(root) != before:
        raise ValueError('Capture changed during audit')
    summary['sources'] = before
    if publish:
        save(dst, summary)
    else:
        compare(summary, read(dst), 'V44')
    return summary


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--workers', type=int, default=3)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    result = audit(args.root, args.publish, args.workers)
    print(result['replay'])
    for mode in protocol('pilot')[0]:
        row = result[mode]
        print(mode, row['successes'], row['breaches'], row['mean_final_mm'],
              row['search']['p95_ms'], row['servo']['frames'])
