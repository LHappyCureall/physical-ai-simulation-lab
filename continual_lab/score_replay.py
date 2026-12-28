"""Replay V52 from recorded RGB-D and hand impulses, and audit the arm telemetry."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from fidelity_lab.native import Verifier
from object_lab.arm_score import _hand_impulses, _physical_readback
from object_lab.observations import digest
from object_lab.score import save
from passage_lab import servo
from pose_lab.arm_score import _evidence, _pose_error
from pose_lab.audit import compare, read
from reach_lab.robot import V33_WEIGHTS
from refine_lab.replay import episode
from refine_lab.score import sources
from sequence_lab.score import _check_log
from unified_lab.arm_score import _scan
from . import robot


def _jobs(root, block=None, split=None, case=None, mode=None):
    """An active capture can be inspected after one complete NPZ + JSON pair."""
    if block is None:
        if any(x is not None for x in (split, case, mode)):
            raise ValueError('For inspection use --block, --split and --case together')
        for name in robot.BLOCKS:
            modes, _, layouts = robot.protocol(name)
            for level in ('low', 'high'):
                yield root/name/level, name, level, modes, enumerate(layouts(level))
        return
    if case is None or split is None:
        raise ValueError('Choose both a split and a case for single-layout inspection')
    modes, _, source = robot.protocol(block)
    layouts = list(source(split))
    if not 0 <= case < len(layouts) or (mode is not None and mode not in modes):
        raise ValueError('Case or policy outside this protocol')
    src = root if (root/'scan.npz').is_file() else root/block/split
    yield src, block, split, (mode,) if mode else modes, [(case, layouts[case])]


def _arm(src, stem, identity, layout, scan, meta):
    """Telemetry checks run separately from the controller's observation pipeline."""
    log = read(src/(stem+'.json'))
    if (log['split'], log['case'], log['mode']) != identity:
        raise ValueError('Recording identity mismatch')
    with np.load(src/(stem+'.npz'), allow_pickle=False) as z:
        trace = {k: z[k] for k in ('ticks', 'actions', 'observed', 'state', 'q', 'tcp', 'phase',
                                   'paddle', 'contact', 'command_id', 'hz', 'initial', 'goal', 'K', 'T')}
    initial, goal, props = map(np.asarray, layout)
    np.testing.assert_allclose(trace['initial'], initial, atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(trace['goal'], goal, atol=1.e-7, rtol=0.)
    np.testing.assert_array_equal(trace['K'], scan[0])
    np.testing.assert_array_equal(trace['T'], scan[1])
    _check_log(trace, log, robot.BUDGET)
    sensors = _evidence(trace, log)
    np.testing.assert_allclose(_hand_impulses(trace['ticks'], trace['paddle']),
                               log['hand_impulse_Ns'], atol=1.e-9, rtol=0.)
    if (_pose_error(trace['state'][0, :, :7], initial) > [1., 1.]).any():
        raise ValueError('Reset differs from schedule')
    if meta is not None:
        _physical_readback(meta, log['properties'], props)
    return len(trace['phase']), sensors


def _recordings(job, controller, models, *, inspect):
    src, block, split, modes, layouts = job
    meta = read(src/'manifest.json') if (src/'manifest.json').exists() else None
    if meta is None and not inspect:
        raise ValueError('Missing manifest')
    if meta and (meta['split'], meta['block']) != (split, block):
        raise ValueError('Unexpected recording folder')
    scan = _scan(src/'scan.npz', meta['scan_sha256'] if meta else digest(src/'scan.npz'))
    totals = dict(trials=0, decisions=0, servo_updates=0, physics_ticks=0, strokes=0)
    telemetry = []
    for i, layout in layouts:
        for mode in modes:
            stem = f'{mode}-{i:03d}'
            ticks, sensors = _arm(src, stem, (split, i, mode), layout, scan, meta)
            n, updates = episode(src, stem, models, scan, controller=controller,
                                  select_servo=getattr(controller, 'select_servo', servo.select))
            totals['trials'] += 1
            totals['decisions'] += n
            totals['servo_updates'] += updates
            totals['physics_ticks'] += ticks
            totals['strokes'] += len(sensors)
            telemetry.extend(sensors)
            if inspect:
                print(f'{stem} verified {n} decisions, {updates} visual updates and {ticks} ticks')
    details = dict(manifest_available=meta is not None,
                   min_max_joint_swing_rad=min((x['max_joint_swing_rad'] for x in telemetry), default=None),
                   mean_nominal_tcp_end_error_mm=(float(np.mean([x['tcp_end_error_mm'] for x in telemetry]))
                                                   if telemetry else None))
    print(f'{block}/{split} checked {totals}', flush=True)
    return dict(**totals, **details)


def replay(root, *, block=None, split=None, case=None, mode=None, publish=False, workers=3):
    root = Path(root)
    jobs = list(_jobs(root, block, split, case, mode))
    inspect = block is not None
    target = root/'scores/replay.json'
    if inspect and publish:
        raise ValueError('Single-layout inspection cannot publish results')
    if not inspect:
        if publish and target.exists():
            raise FileExistsError(target)
        checksums = read(root/'scores/sources.json')
        compare(sources(root), checksums, 'captures')
    from . import planner
    models = planner.load_models(robot.MODEL)
    models[2]['engine'] = Verifier(V33_WEIGHTS, workers=workers)
    try:
        parts = {}
        for job in jobs:
            name, level = job[1:3]
            parts[f'{name}/{level}'] = _recordings(job, planner, models, inspect=inspect)
    finally:
        models[2]['engine'].close()
    total = {k: sum(r[k] for r in parts.values())
             for k in ('trials', 'decisions', 'servo_updates', 'physics_ticks', 'strokes')}
    result = dict(total=total, blocks=parts)
    if not inspect:
        compare(sources(root), checksums, 'captures after replay')
        if publish:
            save(target, result)
        else:
            compare(result, read(target), 'replay')
    return result


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--block', choices=tuple(robot.BLOCKS))
    cli.add_argument('--split', choices=('low', 'high', 'dev'))
    cli.add_argument('--case', type=int)
    cli.add_argument('--mode')
    cli.add_argument('--workers', type=int, default=3)
    cli.add_argument('--publish', action='store_true')
    print(replay(**vars(cli.parse_args())))
