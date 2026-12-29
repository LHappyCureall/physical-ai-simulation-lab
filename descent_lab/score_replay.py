"""Reconstruct V128 decisions and feedback from RGB-D, joint encoders and previous impulses."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from cycle_lab.score_replay import jobs as batches
from fidelity_lab.native import Verifier
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from reach_lab.robot import V33_WEIGHTS
from refine_lab.replay import feedback
from refine_lab.score import sources
from sequence_lab.replay import check as numeric
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate

from . import robot
from .score_protocol import DESIGN, FAMILIES, TEST, verify_schedule
from .score_trace import load, physical


def check(actual, logged, key):
    """Position-sensitive comparison including mixed null and dictionary shortlist rows."""
    if isinstance(actual, dict):
        if not isinstance(logged, dict) or actual.keys() != logged.keys():
            raise ValueError('Changed fields at '+key)
        for k, v in actual.items():
            check(v, logged[k], key+'.'+k)
    elif isinstance(actual, list) and any(v is None or isinstance(v, dict) for v in actual):
        if not isinstance(logged, list) or len(actual) != len(logged):
            raise ValueError('Changed number of alternatives at '+key)
        for i, (a, b) in enumerate(zip(actual, logged, strict=True)):
            check(a, b, f'{key}[{i}]')
    elif actual is None or isinstance(actual, bool):
        if actual is not logged:
            raise ValueError('Changed flag at '+key)
    else:
        numeric(actual, logged, key)


def descend(z, offset, p, args, scan, controller):
    """Choose the frame at the expected tick without reading the logged acceptance flag."""
    mode = args[5]
    if mode == 'novision' or 'descent128' not in p:
        return offset
    k = len(args[-1])
    tick = int(z['ticks'][k]) + 156 + 44
    attempts = 0
    while p['commands']:
        attempts += 1
        if attempts > 2 or offset >= len(z['pre_ticks']) or tick != z['pre_ticks'][offset]:
            raise ValueError('Missing RGB-D at descent check')
        obs = estimate(z['pre_rgb'][offset], z['pre_depth'][offset], *scan, tabletop=True)
        np.testing.assert_allclose(obs, z['pre_pose'][offset], atol=1.e-6, rtol=0., equal_nan=True)
        tcp = controller.encoder(z['q'][tick])
        retreat = controller.preflight(p, obs, tick, *args, tcp=tcp)
        offset += 1
        if not retreat:
            break
        tick += 72 + 156 + 156 + 44
    return offset


def episode(z, log, models, scan, controller):
    mode, history, poses = log['mode'], [], []
    servo = hover = calls = 0
    for k in range(robot.BUDGET+1):
        current = estimate(z['rgb'][k], z['depth'][k], *scan, tabletop=True)
        poses.append(current)
        if k:
            lo, hi = z['ticks'][k-1:k+1]
            impulse = float(z['paddle'][lo:hi].sum(dtype=float))
            history.append((poses[-2], command, current, impulse))
        if k == robot.BUDGET or not np.isfinite(current).all():
            break
        args = (current.copy(), z['goal'].copy(), robot.BUDGET-k, models, scan[2], mode, list(history))
        predicted = controller.plan(*args)
        hover = descend(z, hover, predicted, args, scan, controller)
        logged = dict(log['plans'][k])
        logged.pop('planning_ms')
        check(predicted, logged, f"{log['split']}.{log['case']}.{mode}.{k}")
        calls += 1
        if not predicted['commands']:
            break
        command = np.asarray(predicted['commands'][0])
        policy = controller.select_servo(mode, k, predicted)
        if policy is not None:
            target = np.asarray(predicted['predicted'][0])
            servo = feedback(z, scan, k, command, poses, target, servo, policy=policy)
    if calls != len(log['plans']) or hover != len(z['pre_ticks']) or servo != len(z['servo_ticks']):
        raise ValueError('Unexpected decision, hover or servo frame count')
    np.testing.assert_allclose(poses, z['observed'], atol=1.e-6, rtol=0., equal_nan=True)
    np.testing.assert_allclose(np.asarray([h[1] for h in history]).reshape(-1, 5),
                               z['actions'], atol=1.e-7, rtol=0.)
    return dict(trials=1, decisions=calls, servo_updates=servo, preflight_updates=hover,
                physics_ticks=len(z['phase']), strokes=len(history))


def total(rows):
    return {k: sum(row[k] for row in rows) for k in rows[0]}


def recordings(job, controller, models, *, single):
    src, block, split, modes, layouts = job
    meta = read(src/'manifest.json') if (src/'manifest.json').is_file() else None
    if meta is None and not single:
        raise ValueError('Missing capture manifest')
    if meta and (meta['split'], meta['block']) != (split, block):
        raise ValueError('Wrong simulation split')
    scan = _scan(src/'scan.npz', meta['scan_sha256'] if meta else digest(src/'scan.npz'))
    rows = []
    for i, layout in layouts:
        for mode in modes:
            stem = f'{mode}-{i:03d}'
            z, log = load(src/stem, (split, i, mode))
            physical(z, log, layout, meta, scan)
            rows.append(episode(z, log, models, scan, controller))
    counts = total(rows)
    print(f'{block}/{split} checked {counts}', flush=True)
    return counts


def replay(root, *, workers=1, publish=False, **selection):
    from . import planner
    root = Path(root)
    single = selection.get('block') is not None
    jobs = list(batches(root, bench=robot, schedule=verify_schedule, **selection))
    if publish and single:
        raise ValueError('Cannot publish a subset')
    path = root/'scores/replay.json'
    if not single:
        robot.independence()
        if publish and path.exists():
            raise FileExistsError(path)
        raw = read(root/'scores/sources.json')
        compare(sources(root), raw, 'raw recordings')
    models = planner.load_models(robot.MODEL)
    models[2]['engine'] = Verifier(V33_WEIGHTS, workers=workers)
    try:
        parts = {job[1]+'/'+job[2]: recordings(job, planner, models, single=single) for job in jobs}
    finally:
        models[2]['engine'].close()
    counts = total(list(parts.values()))
    report = dict(total=counts, blocks=parts)
    if not single:
        for block in TEST:
            families, n, modes = DESIGN[block]
            for split in families:
                if parts[block+'/'+split]['trials'] != n*len(modes):
                    raise ValueError('Incomplete replay')
        expected = read(root/'scores/summary.json')['all_runs']
        compare(counts, {k: expected[k] for k in counts}, 'replay coverage')
        compare(sources(root), raw, 'raw recordings after replay')
        if publish:
            save(path, report)
        else:
            compare(report, read(path), 'sensor replay')
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--block', choices=DESIGN)
    parser.add_argument('--split', choices=FAMILIES)
    parser.add_argument('--case', type=int)
    parser.add_argument('--mode')
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    print(replay(**vars(parser.parse_args())))
