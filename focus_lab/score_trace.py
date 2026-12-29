"""Replay both cameras and check that branches share the same executed probe."""
from hashlib import sha256

import numpy as np

from descent_lab.score_trace import load, measure, physical
from pose_lab.arm_score import HZ, _pose_error
from reserve_lab.servo import frequency
from unified_lab.vision import estimate
from . import view


def fingerprint(z):
    """Hash exactly the shared state samples, probe command and raw sensor data."""
    end = int(z['ticks'][1])
    sizes = dict(state=end+1, q=end+1, tcp=end+1, phase=end, command_id=end, paddle=end,
                 contact=end, actions=1, ticks=2, rgb=2, depth=2, burst_rgb=2, burst_depth=2)
    digest = sha256()
    for name, n in sizes.items():
        a = z[name][:n]
        if len(a) != n:
            raise ValueError('Truncated shared prefix '+name)
        digest.update(f'{name} {a.dtype.str} {a.shape}'.encode('ascii'))
        digest.update(a.tobytes())
    return digest.hexdigest()


def probe(z, scan, mode, observed, shifts):
    end = int(z['ticks'][1])
    initial = z['state'][end].astype(float)
    restored = z['restored'].astype(float)
    if restored.shape != (3, 13) or not np.isfinite(restored).all():
        raise ValueError('Missing post-probe transforms and velocities')
    np.testing.assert_allclose(restored, initial, atol=1.e-5, rtol=0.)
    top = estimate(z['rgb'][1], z['depth'][1], *scan, tabletop=True)
    fused = observed[1]

    def xy(a, b):
        return [float(d) if np.isfinite(d) else None
                for d in 1000.*np.linalg.norm(a[:, :2]-b[:, :2], axis=1)]

    def angle(a):
        values = _pose_error(a, initial[:, :7])
        out = np.full(3, np.nan)
        out[view.valid(a)] = values[:, 1]
        return [float(d) if np.isfinite(d) else None for d in out]

    if shifts != xy(fused, top):
        raise ValueError('Different post-probe pose change')
    return dict(sha256=fingerprint(z), ticks=end, command=z['actions'][0].tolist(),
                extra=0 if mode in ('v128', 'nosync') else 2, correction_mm=shifts,
                restore_max_abs=float(abs(restored-initial).max()),
                top_error_mm=xy(top, initial), error_mm=xy(fused, initial),
                top_angle_deg=angle(top), angle_deg=angle(fused))


def reconstruct(z, mode, scan):
    """Check stream sizes and reproduce selection and fusion without logged poses."""
    if (z['burst_rgb'].shape != (2, 360, 640, 3) or z['burst_depth'].shape != (2, 360, 640)):
        raise ValueError('Missing or misaligned post-probe images')
    for name, size in (('pre', (360, 640)), ('servo', (360, 640)), ('aux', (view.H, view.W))):
        ticks = z[name+'_ticks']
        n = len(ticks)
        if n and (ticks.dtype.kind not in 'iu' or np.any(np.diff(ticks) <= 0)
                  or ticks[0] < z['ticks'][1] or ticks[-1] >= len(z['phase'])):
            raise ValueError('Invalid camera timestamps for '+name)
        if n and (z[name+'_rgb'].shape != (n, *size, 3) or z[name+'_depth'].shape != (n, *size)):
            raise ValueError('Misaligned camera channels for '+name)
        if name != 'aux':
            ms = z[name+'_ms']
            if ms.shape != (n,) or np.any(ms <= 0.) or not np.isfinite(ms).all():
                raise ValueError('Invalid registration time')
    observed, pre, servo, metrics = view.inputs(z, scan, mode)
    for key, value in (('observed', observed), ('pre_pose', pre), ('servo_pose', servo)):
        if len(value) != len(z[key]):
            raise ValueError('Incorrect pose coverage for '+key)
        if len(value):
            np.testing.assert_allclose(z[key], value, atol=1.e-6, rtol=0., equal_nan=True)
    return observed, pre, servo, metrics


def visibility(z, name, j, pose, metric):
    """Separate recovered measurements from poses already visible overhead."""
    t = int(z[name+'_ticks'][j])
    before = np.array(metric['top_visible'], dtype=bool)
    present = view.valid(pose)
    gained = present & ~before
    if (metric['tick'] != t or metric['primary'] != int(before.sum())
            or metric['gained'] != int(gained.sum()) or metric['valid'] != int(present.sum())):
        raise ValueError('Incorrect recovered body count')
    err = _pose_error(pose[gained], z['state'][t, gained, :7])
    return dict(primary=int(before.sum()), valid_poses=int(present.sum()), requested=bool(metric['requested']),
                gained=int(gained.sum()), recovered=np.flatnonzero(gained).tolist(),
                recovered_xyz_mm=err[:, 0].tolist(), recovered_deg=err[:, 1].tolist())


def checks(z, log, observed, poses, metrics):
    records = [(k, f) for k, p in enumerate(log['plans']) for f in p.get('descent128', {}).get('checks', [])]
    frames = []
    for j, ((k, f), pose, info) in enumerate(zip(records, poses, metrics, strict=True)):
        t = f['tick']
        if t != z['pre_ticks'][j] or z['phase'][t-1] != 1 or z['command_id'][t-1] != k:
            raise ValueError('Preflight sample outside recorded descent')
        visible = view.valid(pose)
        diff = _pose_error(pose, z['state'][t, :, :7])
        if visible.tolist() != f['visible']:
            raise ValueError('Changed visibility mask')
        delta = np.where(visible[:, None], pose[:, :2]-observed[k, :, :2], 0.)
        np.testing.assert_allclose(f['shift_mm'], 1000.*np.linalg.norm(delta, axis=1), atol=.001, rtol=0.)
        fk_error = float(1000.*np.linalg.norm(z['tcp'][t]-f['tcp']))
        before = z['paddle'][t-200:t].sum(dtype=float)
        if f['retreat']:
            stop = t+72+156
            rise = float(1000.*(z['tcp'][t+72, 2]-z['tcp'][t, 2]))
            park = float(1000.*np.linalg.norm(z['tcp'][stop]-[.305, 0., .2]))
        else:
            stop = int(z['ticks'][k+1])
            rise = park = None
        hit = np.flatnonzero(z['paddle'][t-200:stop].max(1) > 1.e-7)
        frames.append(dict(stroke=k, tick=t, index=f['index'], retreat=f['retreat'],
                           rise_mm=rise, park_error_mm=park, fk_error_mm=fk_error,
                           hand_before_ns=float(before), hand_first_tick=int(hit[0]+t-199) if len(hit) else None,
                           ms=float(z['pre_ms'][j]), visible=visible.tolist(),
                           xyz_mm=float(diff[:, 0].mean()) if len(diff) else None,
                           rotation_deg=float(diff[:, 1].mean()) if len(diff) else None,
                           tcp_mm=(1000.*z['tcp'][t]).tolist(),
                           **visibility(z, 'pre', j, pose, info)))
    return frames


def schedule(z, k, command, policy):
    """Map policy-local times to the measured motion after any withdrawal."""
    start, end = map(int, z['ticks'][k:k+2])
    phase = z['phase'][start:end]
    forward = int(np.flatnonzero(phase == 2)[0])
    length = (round(HZ*(command[4]+.16)) if getattr(policy, 'include_lift', False)
              else int(HZ*command[4]))
    previous = -1
    for offset in policy.schedule(command):
        if not previous < offset < length or phase[forward+offset] not in (2, 3):
            raise ValueError('Invalid servo feedback schedule')
        previous = offset
        yield int(offset), int(start + forward + offset)


def inherited_shift(command, actual, base):
    """Change to the inherited setpoint along the stroke and to its left, in mm."""
    u = command[2:4]-command[:2]
    u = u/max(1.e-9, np.linalg.norm(u))
    diff = 1000.*(actual-base)
    return dict(fine_along_mm=float(u@diff), fine_left_mm=float(np.array([-u[1], u[0]])@diff))


def feedback(z, log, select, poses, metrics, observed):
    plan = log['plans']
    delta = z['servo_delta']
    if len(delta) != len(poses):
        raise ValueError('Incomplete servo correction log')
    if len(delta) and (delta.shape != (len(poses), 2) or not np.isfinite(delta).all()
                       or np.any(np.linalg.norm(delta, axis=1) > .01000001)):
        raise ValueError('Invalid servo correction')
    if any(p['requested_hz'] != 0. for p in plan[len(z['actions']):]):
        raise ValueError('Unexpected feedback frequency on a stop')
    times = []
    for k, cmd in enumerate(z['actions']):
        policy = select(log['mode'], k, plan[k])
        if plan[k]['requested_hz'] != frequency(policy):
            raise ValueError('Requested feedback frequency differs from policy')
        if policy is not None:
            inherited = select('v128', k, plan[k])
            if frequency(inherited) != frequency(policy):
                raise ValueError('Mismatched comparison rate')
            times.extend((k, local, tick, inherited) for local, tick in schedule(z, k, cmd, policy))
    frames = []
    for j, ((k, local, t, inherited), pose, info) in enumerate(zip(times, poses, metrics, strict=True)):
        if z['servo_ticks'][j] != t:
            raise ValueError('Wrong feedback tick')
        # Recompute only this setpoint under the previous servo. Condition it
        # on the measured pose, controller state and actual preceding command.
        previous = np.zeros(2) if not j or times[j-1][0] != k else delta[j-1].copy()
        cmd = z['actions'][k]
        base = inherited.feedback(pose, observed[k], observed[0], z['goal'], cmd,
                                  np.asarray(plan[k]['predicted'][0]), local, previous)
        error = _pose_error(pose[:1], z['state'][t, :1, :7])
        frames.append(dict(stroke=k, tick=t, ms=float(z['servo_ms'][j]), hz=plan[k]['requested_hz'],
                           lift=bool(z['phase'][t] == 3), correction_mm=float(1000.*np.linalg.norm(delta[j])),
                           target_xyz_mm=float(error[0, 0]) if len(error) else None,
                           target_deg=float(error[0, 1]) if len(error) else None,
                           **inherited_shift(cmd, delta[j], base),
                           **visibility(z, 'servo', j, pose, info)))
    return frames


def sensing(z, log, scan, select):
    if log['shared_probe'] is not True:
        raise ValueError('Unshared first push')
    observed, pre, servo, metrics = reconstruct(z, log['mode'], scan)
    errors = _pose_error(observed, z['state'][z['ticks'], :, :7])
    return dict(valid_poses=len(errors), expected_poses=3*len(observed),
                mean_pose_xyz_mm=float(errors[:, 0].mean()) if len(errors) else None,
                mean_pose_deg=float(errors[:, 1].mean()) if len(errors) else None,
                probe=probe(z, scan, log['mode'], observed, metrics['probe_mm']),
                preflight=checks(z, log, observed, pre, metrics['pre']),
                servo=feedback(z, log, select, servo, metrics['servo'], observed))
