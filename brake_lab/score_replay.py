"""Regenerate V144 search, safety decisions and steering using recorded sensors and the frozen policy."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from cycle_lab.score_replay import jobs as batches
from descent_lab.score_replay import total
from fidelity_lab.native import Verifier
from descent_lab.score_replay import check
from focus_lab.score_replay import descend
from focus_lab.score_trace import fingerprint, load, physical, reconstruct, schedule
from object_lab.observations import digest
from unified_lab.arm_score import _scan
from object_lab.score import save
from pose_lab.audit import compare, read
from reach_lab.robot import V33_WEIGHTS
from refine_lab.score import sources

from . import robot
from .score_trace import event_match
from .score_protocol import DESIGN, FAMILIES, TEST, verify_schedule


def episode(z, log, models, scan, controller):
    mode, history, last = log['mode'], [], None
    if len(log['events']) != len(z['actions']):
        raise ValueError('Missing event stream')
    poses, pre, servo, metrics = reconstruct(z, mode, scan)
    index = hover = calls = 0
    for k in range(robot.BUDGET+1):
        current = poses[k]
        if k:
            lo, hi = z['ticks'][k-1:k+1]
            impulse = float(z['paddle'][lo:hi].sum(dtype=float))
            history.append((poses[k-1], command, current, impulse))
        if k == robot.BUDGET or not np.isfinite(current).all():
            break
        args = (current.copy(), z['goal'].copy(), robot.BUDGET-k, models, scan[2], mode, list(history))
        predicted = controller.plan(*args, last_event=last)
        hover = descend(z, hover, predicted, args, pre, controller)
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
            desired = np.zeros(2)
            for local, tick in schedule(z, k, command, policy):
                if index >= len(servo) or tick != z['servo_ticks'][index]:
                    raise ValueError('Misplaced feedback exposure')
                desired = policy.feedback(servo[index], current, poses[0], z['goal'], command,
                                          target, local, desired)
                np.testing.assert_allclose(desired, z['servo_delta'][index], atol=1.e-8, rtol=0.)
                index += 1
        events = getattr(policy, 'events', [])
        event_match(events, log['events'][k], f"Events at push {k+1}")
        last = events[-1] if events else None
    if calls != len(log['plans']) or hover != len(pre) or index != len(servo):
        raise ValueError('Unexpected decision, hover or servo frame count')
    np.testing.assert_allclose(np.asarray([h[1] for h in history]).reshape(-1, 5),
                               z['actions'], atol=1.e-7, rtol=0.)
    aux = sum(r['requested'] for channel in ('pre', 'servo') for r in metrics[channel])
    if aux != len(z['aux_ticks']):
        raise ValueError('Unreplayed auxiliary view')
    return dict(trials=1, decisions=calls, servo_updates=index, preflight_updates=hover,
                physics_ticks=len(z['phase']), strokes=len(history), aux_views=aux)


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
        probes = set()
        for mode in modes:
            stem = f'{mode}-{i:03d}'
            z, log = load(src/stem, (split, i, mode))
            physical(z, log, layout, meta, scan)
            probes.add(fingerprint(z))
            rows.append(episode(z, log, models, scan, controller))
        if len(probes) != 1:
            raise ValueError('Mismatched physical prefix')
    counts = total(rows)
    print(f'{block}/{split} checked {counts}', flush=True)
    return counts


def jobs_for(root, block=None, split=None, case=None, mode=None):
    """A finished split can be inspected together, including a short development run."""
    if block is None or case is not None:
        return list(batches(root, block, split, case, mode, bench=robot, schedule=verify_schedule))
    families, allowed, generate = verify_schedule(robot, block)
    if split not in families:
        raise ValueError('A subset needs a known split')
    src = root if (root/'scan.npz').exists() else root/block/split
    if (src/'failed.txt').exists() or (src/'complete.txt').read_text().strip() != 'OK':
        raise ValueError('Use --case for a split still in progress')
    data = read(src/'manifest.json')
    modes = tuple(data['modes'])
    if not modes or not set(modes) <= set(allowed) or len(modes) != len(set(modes)):
        raise ValueError('Unexpected control roster')
    n = len(data['recordings']) // len(modes)
    layouts = list(generate(split))
    expected = [f'{m}-{i:03d}' for i in range(n) for m in modes]
    if not 0 < n <= len(layouts) or data['recordings'] != expected or mode and mode not in modes:
        raise ValueError('Incomplete or inconsistent control panel')
    return [(src, block, split, (mode,) if mode else modes, enumerate(layouts[:n]))]


def replay(root, *, workers=1, publish=False, **selection):
    from . import planner
    root = Path(root)
    single = selection.get('block') is not None
    jobs = jobs_for(root, **selection)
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
        summary = read(root/'scores/summary.json')
        expected = dict(summary['all_runs'])
        expected['aux_views'] = sum(r[kind]['refreshed']
                                    for key in ('focus', 'ablation_focus')
                                    for r in summary[key]['by_mode'].values()
                                    for kind in ('preflight', 'servo'))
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
    parser.add_argument('--block', choices=(*DESIGN, 'smoke'))
    parser.add_argument('--split', choices=FAMILIES)
    parser.add_argument('--case', type=int)
    parser.add_argument('--mode')
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    print(replay(**vars(parser.parse_args())))
