"""Audit the recorded Panda decisions from pixels and report paired target errors."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .camera import estimate
from .planner import cases, load_models, plan

MODES = ('open', 'closed')
BUDGET = 3
HZ = 240
BOOTSTRAP = 5000
SEED = 15137
COMMAND_TOL = 1.e-4  # metres for XY, seconds for duration


def _load(path):
    return json.loads(path.read_text(encoding='utf8'))


def _commands(rows):
    return np.asarray(rows, dtype=float).reshape(-1, 5)


def _match(a, b):
    return bool(np.allclose(a, b, rtol=0., atol=COMMAND_TOL))


def _pose_error(observed, actual):
    """Ignore quaternion sign. Misses are counted independently of finite errors."""
    use = np.isfinite(observed).all(-1)
    if not use.any():
        return np.empty((0, 2))
    x, y = observed[use], actual[use]
    distance = np.linalg.norm(x[:, :3]-y[:, :3], axis=1)*1000
    angle = (Rotation.from_quat(x[:, 3:7]).inv()*Rotation.from_quat(y[:, 3:7])).magnitude()
    return np.column_stack((distance, np.rad2deg(angle)))


def _replay(rgb, depth, K, T, goal, mode, models):
    """Reconstruct each decision independently of states, sensors, actions and logs."""
    observed, decisions, actions, pending = [], [], [], []
    status = 'budget'
    for k in range(BUDGET+1):
        if k >= len(rgb) or k >= len(depth):
            raise ValueError('Missing camera frame for replay')
        pose = estimate(rgb[k], depth[k], K, T)
        observed.append(pose)
        if k == BUDGET:
            break
        if k == 0 or mode == 'closed':
            if not np.isfinite(pose).all():
                status = 'lost pose'
                break
            decision = plan(pose, goal, BUDGET-k, models)
            decisions.append(decision)
            pending = list(decision['commands'])
        if not pending:
            status = 'planner stop'
            break
        actions.append(pending.pop(0))
    return np.stack(observed), decisions, _commands(actions), status


def _check_decision(logged, replay):
    expected, got = _commands(logged['commands']), _commands(replay['commands'])
    if (logged.get('evaluated') != replay.get('evaluated') or logged.get('reason') != replay.get('reason')
            or expected.shape != got.shape or not _match(expected, got)):
        raise ValueError('Recomputed beam search selected a different action sequence')
    if len(got):
        x, y = np.asarray(logged['predicted']), np.asarray(replay['predicted'])
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Invalid predicted poses')
        err = _pose_error(x, y)
        if err[:, 0].max() > .1 or err[:, 1].max() > .05:
            raise ValueError('Predicted trajectory disagrees with planner trace')
        np.testing.assert_allclose(logged['cost_m'], replay['cost_m'], atol=1.e-4, rtol=0.)


def _evidence(z, log):
    """Check commands against physics ticks. Measure actual drive tracking and contacts."""
    ticks, actions = z['ticks'], z['actions']
    total = len(z['phase'])
    if (int(z['hz']) != HZ or len(ticks) != len(actions)+1 or ticks[0] != 0
            or ticks[-1] != total or (np.diff(ticks) <= 0).any()):
        raise ValueError('Invalid decision times')
    shapes = dict(state=(total+1, 3, 13), q=(total+1, 9), tcp=(total+1, 3),
                  contact=(total, 3, 3), paddle=(total, 3), command_id=(total,))
    for key, shape in shapes.items():
        if z[key].shape != shape or not np.isfinite(z[key]).all():
            raise ValueError(f'Invalid {key} trajectory')
    np.testing.assert_array_equal(ticks, log['ticks'])
    np.testing.assert_array_equal(z['command_id'], np.repeat(np.arange(len(actions)), np.diff(ticks)))
    np.testing.assert_array_equal(actions, _commands(log['actions']))
    for key in ('contact', 'paddle'):
        if (z[key] < 0).any():
            raise ValueError('Impulses are recorded as magnitudes')
        np.testing.assert_allclose(z[key].sum(0), log[key+'_Ns'], rtol=1e-6, atol=1e-8)
    np.testing.assert_array_equal(z['contact'], z['contact'].swapaxes(1, 2))
    np.testing.assert_array_equal(z['contact'].trace(axis1=1, axis2=2), np.zeros(total))
    sensors = []
    for i, (lo, hi) in enumerate(zip(ticks[:-1], ticks[1:])):
        cmd = actions[i]
        phase = z['phase'][lo:hi]
        push = lo+np.flatnonzero(phase == 2)
        if (not np.array_equal(np.unique(phase), np.arange(6)) or (np.diff(phase) < 0).any()
                or len(push) != int(np.floor(HZ*cmd[4]))):
            raise ValueError('Invalid execution phases')
        # The pusher tracks a servo target, so report tracking errors separately.
        start, end = push[0], push[-1]+1
        tcp = z['tcp'][[start, end], :2]
        err = np.linalg.norm(tcp-cmd[:4].reshape(2, 2), axis=1)*1000
        swing = float(np.ptp(z['q'][lo:hi+1, :7], axis=0).max())
        if swing <= 1.e-5:
            raise ValueError('No joint motion during the logged stroke')
        sensors.append(dict(paddle_Ns=float(z['paddle'][lo:hi].sum()),
                            target_Ns=float(z['paddle'][lo:hi, 0].sum()),
                            contact_Ns=float(np.triu(z['contact'][lo:hi], 1).sum()),
                            tcp_start_error_mm=float(err[0]), tcp_end_error_mm=float(err[1]),
                            peak_push_speed_m_s=float(HZ*np.linalg.norm(
                                np.diff(z['tcp'][start:end+1], axis=0), axis=1).max()),
                            max_joint_swing_rad=swing))
    return sensors


def _trial(src, split, i, mode, initial, goal, model):
    stem = src/f'{mode}-{i:03d}'
    log = _load(stem.with_suffix('.json'))
    if (log['split'], log['case'], log['mode']) != (split, i, mode):
        raise ValueError(f'Wrong recording for {stem.name}')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as archive:
        z = dict(archive)
    np.testing.assert_allclose(z['initial'], initial, atol=1e-7)
    np.testing.assert_allclose(z['goal'], goal, atol=1e-7)
    observed, decisions, actions, status = _replay(z['rgb'], z['depth'], z['K'], z['T'], goal, mode, model)
    if (status != log['status'] or len(z['rgb']) != len(observed) or len(z['depth']) != len(observed)
            or len(decisions) != len(log['plans']) or actions.shape != z['actions'].shape):
        raise ValueError(f'Inconsistent stop or observation count in {stem.name}')
    np.testing.assert_allclose(observed, z['observed'], atol=1.e-6, rtol=0., equal_nan=True)
    np.testing.assert_allclose(actions, z['actions'], atol=COMMAND_TOL, rtol=0.)
    np.testing.assert_array_equal(z['ticks'][:len(decisions)], log['planner_ticks'])
    for recorded, decision in zip(log['plans'], decisions):
        _check_decision(recorded, decision)

    # Simulator truth and contact sensors are used only after replaying the planner.
    sensors = _evidence(z, log)
    actual = z['state'][z['ticks'], :, :7]
    distance = np.linalg.norm(actual[:, 0, :2]-goal, axis=1)*1000
    errors = _pose_error(observed, actual)
    first_queue = _commands(log['plans'][0]['commands']) if decisions else _commands([])
    initial_changes = sum(not _match(x, y) for x, y in zip(z['actions'][1:], first_queue[1:]))
    result = dict(distance_mm=distance.tolist(), final_mm=float(distance[-1]), strokes=len(actions),
                  status=status, planner_calls=len(decisions), valid_poses=len(errors),
                  changed_vs_initial=initial_changes, sensors=sensors)
    return result, z['actions'], errors


def _summary(rows):
    final = np.array([r['final_mm'] for r in rows])
    sensors = [s for r in rows for s in r['sensors']]
    return dict(mean_final_mm=float(final.mean()), median_final_mm=float(np.median(final)),
                within_10_mm=int((final <= 10).sum()), within_20_mm=int((final <= 20).sum()),
                strokes=len(sensors), lost=sum(r['status'] == 'lost pose' for r in rows),
                stopped=sum(r['status'] == 'planner stop' for r in rows),
                planner_calls=sum(r['planner_calls'] for r in rows),
                paddle_Ns=sum(s['paddle_Ns'] for s in sensors),
                contact_Ns=sum(s['contact_Ns'] for s in sensors),
                strokes_with_contact=sum(s['paddle_Ns'] > 1.e-7 for s in sensors),
                strokes_with_target=sum(s['target_Ns'] > 1.e-7 for s in sensors),
                strokes_with_pair=sum(s['contact_Ns'] > 1.e-7 for s in sensors),
                peak_push_speed_m_s=max((s['peak_push_speed_m_s'] for s in sensors), default=0.),
                changed_vs_initial=sum(r['changed_vs_initial'] for r in rows))


def _pair(index, goal, results, commands):
    a, b = commands['open'], commands['closed']
    compared = max(0, min(len(a), len(b))-1)
    changed = sum(not _match(x, y) for x, y in zip(a[1:], b[1:]))
    return dict(case=index, goal_xy_m=np.asarray(goal).tolist(), **results,
                improvement_mm=results['open']['final_mm']-results['closed']['final_mm'],
                first_matching=_match(a[0], b[0]) if len(a) and len(b) else None,
                compared_after_first=compared, changed_after_first=changed)


def _paired(rows):
    gains = np.array([r['improvement_mm'] for r in rows])
    rng = np.random.default_rng(SEED)
    draws = rng.choice(gains, size=(BOOTSTRAP, len(gains)), replace=True).mean(1)
    return dict(wins=int((gains > 0).sum()), losses=int((gains < 0).sum()), ties=int((gains == 0).sum()),
                improvement_mm=float(gains.mean()), ci95_mm=np.percentile(draws, [2.5, 97.5]).tolist(),
                bootstrap_samples=BOOTSTRAP, seed=SEED,
                comparable_first=sum(r['first_matching'] is not None for r in rows),
                first_matching=sum(r['first_matching'] is True for r in rows),
                compared_after_first=sum(r['compared_after_first'] for r in rows),
                changed_after_first=sum(r['changed_after_first'] for r in rows),
                layouts_changed=sum(r['changed_after_first'] > 0 for r in rows))


def evaluate(src, weights_path, split):
    """Score all paired layouts, retaining stopped and lost-pose trials at their last state."""
    src, weights_path = Path(src), Path(weights_path)
    meta = _load(src/'manifest.json')
    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if digest != meta['model_sha256']:
        raise ValueError('Action checkpoint digest differs from the capture manifest')
    layouts = list(cases(split))
    names = sorted(f'{mode}-{i:03d}' for i in range(len(layouts)) for mode in MODES)
    if (meta['split'] != split or sorted(meta['modes']) != sorted(MODES)
            or sorted(meta['recordings']) != names or meta['stroke_budget'] != BUDGET
            or meta['hz'] != HZ):
        raise ValueError('Expected complete matched trials for this split')
    model = load_models(weights_path)
    records, residuals, total = [], [], 0
    for i, (initial, goal) in enumerate(layouts):
        results, commands = {}, {}
        for mode in MODES:
            results[mode], commands[mode], error = _trial(src, split, i, mode, initial, goal, model)
            residuals.append(error)
            total += 3*(len(commands[mode])+1)
        records.append(_pair(i, goal, results, commands))
    errors = np.concatenate(residuals)
    mean = errors.mean(0).tolist() if len(errors) else [None, None]
    peak = errors.max(0).tolist() if len(errors) else [None, None]
    vision = dict(valid=len(errors), total=total, mean_xyz_mm=mean[0], max_xyz_mm=peak[0],
                  mean_angle_deg=mean[1], max_angle_deg=peak[1])
    scores = {m: _summary([r[m] for r in records]) for m in MODES}
    return dict(split=split, model_sha256=digest, layouts=len(records), stroke_budget=BUDGET,
                **scores, paired=_paired(records), vision=vision, cases=records)
