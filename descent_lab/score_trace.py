"""Score every physical tick, including failed approaches which issued no push."""
from pathlib import Path

import numpy as np

from guard_lab.release import tilt
from object_lab.arm_score import _hand_impulses, _physical_readback
from pose_lab.arm_score import HZ, _pose_error
from pose_lab.audit import read
from refine_lab.score import _servo
from refine_lab.score_metrics import outcome
from sequence_lab.score import _check_log
from unified_lab.vision import estimate
from .score_protocol import PHASES


def load(stem, identity):
    stem = Path(stem)
    log = read(stem.with_suffix('.json'))
    if (log['split'], log['case'], log['mode']) != identity:
        raise ValueError('Mismatched recording')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as data:
        z = dict(data)
    return z, log


def phase_clock(start, command, checks):
    """Build the timeline from the interventions, without assuming fixed-length strokes."""
    lengths, codes = [], []
    def add(phase, length):
        lengths.append(length)
        codes.append(phase)
    for f in checks:
        if f['tick'] != start + sum(lengths) + 156 + 44:
            raise ValueError('Misaligned descent observation')
        if f['retreat']:
            add(0, 156)  # Overhead approach.
            add(1, 44)
            add(0, 72 + 156)  # Exit vertically before returning to park.
    if command is not None:
        add(0, 156)
        add(1, 96)
        push = int(HZ*command[4])
        add(2, push)
        add(3, round(HZ*(command[4]+.16))-push)
        add(4, 192)
        add(5, 48)
    return np.repeat(np.asarray(codes, dtype=int), np.asarray(lengths, dtype=int))


def physical(z, log, layout, meta, scan):
    """Check the original reset, actual physical readback, hand actions, joints and contact clock."""
    _check_log(z, log, 5)
    start, goal, props = map(np.asarray, layout)
    np.testing.assert_allclose(z['initial'], start, atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(z['goal'], goal, atol=1.e-7, rtol=0.)
    np.testing.assert_array_equal(z['K'], scan[0])
    np.testing.assert_array_equal(z['T'], scan[1])
    if meta is not None:
        _physical_readback(meta, log['properties'], props)
    ticks, u, total = z['ticks'], z['actions'], len(z['phase'])
    if (int(z['hz']) != HZ or ticks.shape != (len(u)+1,) or ticks[0] != 0
            or (np.diff(ticks) <= 0).any() or ticks[-1] > total
            or any(z[k].dtype.kind not in 'iu' for k in ('ticks', 'phase', 'command_id'))):
        raise ValueError('Inconsistent physical clock')
    np.testing.assert_array_equal(ticks, log['ticks'])
    np.testing.assert_array_equal(u, np.asarray(log['actions']).reshape(-1, 5))
    for key, shape in dict(state=(total+1, 3, 13), tcp=(total+1, 3), q=(total+1, 9),
                           phase=(total,), command_id=(total,), paddle=(total, 3),
                           contact=(total, 3, 3)).items():
        if z[key].shape != shape or not np.isfinite(z[key]).all():
            raise ValueError('Invalid physical record '+key)
    if (_pose_error(z['state'][0, :, :7], start) > [1., 1.]).any():
        raise ValueError('Reset error exceeds 1 mm or 1 degree')
    np.testing.assert_allclose(np.linalg.norm(z['state'][..., 3:7], axis=-1), 1., atol=1.e-5, rtol=0.)
    for key in ('contact', 'paddle'):
        if (z[key] < 0.).any():
            raise ValueError('Negative impulse magnitude')
        np.testing.assert_allclose(z[key].sum(0), log[key+'_Ns'], rtol=1.e-6, atol=1.e-8)
    np.testing.assert_array_equal(z['contact'], z['contact'].swapaxes(1, 2))
    np.testing.assert_array_equal(z['contact'].trace(axis1=1, axis2=2), np.zeros(total))
    # Only completed pushes enter planner memory. Whole-episode impulses above
    # and all physical outcomes below also include a terminal withdrawal.
    history = _hand_impulses(ticks, z['paddle'][:ticks[-1]])
    np.testing.assert_allclose(history, log['hand_impulse_Ns'], atol=1.e-9, rtol=0.)
    for k, p in enumerate(log['plans']):
        lo = ticks[k]
        hi = ticks[k+1] if k < len(u) else total
        motion = phase_clock(lo, u[k] if k < len(u) else None,
                             p.get('descent128', {}).get('checks', []))
        if not np.array_equal(motion, z['phase'][lo:hi]) or np.any(z['command_id'][lo:hi] != k):
            raise ValueError(f'Motion, retreat or action mismatch at decision {k}')
        if len(motion) and np.ptp(z['q'][lo:hi+1, :7], axis=0).max() <= 1.e-5:
            raise ValueError('No measured joint movement')
    if ticks[-1] < total and len(log['plans']) == len(u):
        raise ValueError('Motion after last decision')


def camera(z, scan, prefix, n):
    rgb, depth = z[prefix+'rgb'], z[prefix+'depth']
    if len(rgb) != n or len(depth) != n:
        raise ValueError('Missing RGB-D frame')
    if not n:
        return np.empty((0, 3, 7))
    if rgb.shape != (*depth.shape, 3) or depth.shape[1:] != z['depth'].shape[1:]:
        raise ValueError('Incompatible RGB-D channels')
    return np.stack([estimate(a, b, *scan, tabletop=True) for a, b in zip(rgb, depth, strict=True)])


def sensing(z, log, scan, select):
    observed = camera(z, scan, '', len(z['ticks']))
    np.testing.assert_allclose(observed, z['observed'], atol=1.e-6, rtol=0., equal_nan=True)
    errors = _pose_error(observed, z['state'][z['ticks'], :, :7])
    records = [(k, f) for k, p in enumerate(log['plans']) for f in p.get('descent128', {}).get('checks', [])]
    count = len(records)
    if (z['pre_ticks'].shape != (count,) or z['pre_ms'].shape != (count,)
            or len(z['pre_pose']) != count or np.any(z['pre_ms'] <= 0.)
            or not np.isfinite(z['pre_ms']).all()
            or (count and (z['pre_ticks'].dtype.kind not in 'iu' or np.any(np.diff(z['pre_ticks']) <= 0)))):
        raise ValueError('Incomplete preflight telemetry')
    poses = camera(z, scan, 'pre_', count)
    frames = []
    for j, (k, f) in enumerate(records):
        t = f['tick']
        if (t != z['pre_ticks'][j] or z['phase'][t-1] != 1 or z['command_id'][t-1] != k):
            raise ValueError('Preflight RGB-D sample outside recorded descent')
        np.testing.assert_allclose(poses[j], z['pre_pose'][j], atol=1.e-6, rtol=0., equal_nan=True)
        visible = np.isfinite(poses[j]).all(-1)
        diff = _pose_error(poses[j], z['state'][t, :, :7])
        if visible.tolist() != f['visible']:
            raise ValueError('Changed visibility mask')
        delta = np.where(visible[:, None], poses[j, :, :2]-observed[k, :, :2], 0.)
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
                           ms=float(z['pre_ms'][j]), valid_poses=len(diff), visible=visible.tolist(),
                           xyz_mm=float(diff[:, 0].mean()) if len(diff) else None,
                           rotation_deg=float(diff[:, 1].mean()) if len(diff) else None,
                           tcp_mm=(1000.*z['tcp'][t]).tolist()))
    feedback = _servo(z, log['mode'], log['plans'], scan, select_servo=select)
    for f in feedback:
        f.update(hz=log['plans'][f['stroke']]['requested_hz'], lift=bool(z['phase'][f['tick']] == 3))
    return dict(valid_poses=len(errors), expected_poses=3*len(observed),
                mean_pose_xyz_mm=float(errors[:, 0].mean()) if len(errors) else None,
                mean_pose_deg=float(errors[:, 1].mean()) if len(errors) else None,
                preflight=frames, servo=feedback)


def measure(z, plans):
    """Join full-resolution drift and tilt to the executed pushes and optional abort interval."""
    state, ticks, phase = z['state'], z['ticks'], z['phase']
    row, strokes, transverse = outcome(z)
    xy = state[:, :, :2].astype(float)
    drift = 1000.*np.linalg.norm(xy[:, 1:] - xy[0, 1:], axis=-1)
    miss = 1000.*np.linalg.norm(xy[:, 0] - z['goal'], axis=-1)
    inclination = tilt(state[:, :, 3:7].astype(float))
    total = len(phase)

    def event(t, body):
        return dict(push=int(z['command_id'][t-1])+1, tick=t, phase=PHASES[phase[t-1]], body=body)

    crossing = row['first_breach_tick']
    row['crossing'] = None if crossing is None else event(crossing, int(drift[crossing].argmax())+1)
    high = np.flatnonzero(inclination.max(1) >= 45.)
    first = None
    if len(high):
        t = int(high[0])
        body = int(inclination[t].argmax())
        first = dict(event(t, body), tilt_deg=float(inclination[t, body]),
                     drift_mm=float(1000.*np.linalg.norm(xy[t, body] - xy[0, body])))
    row['tip'] = dict(first=first, peak_deg=inclination.max(0).tolist(),
                      final_deg=inclination[-1].tolist())

    def interval(k, lo, hi):
        trace = drift[lo:hi+1]
        unsafe = np.flatnonzero(trace.max(1) > 20.)
        at = lo+int(unsafe[0]) if len(unsafe) else None
        hand = z['paddle'][lo:hi]
        first = np.flatnonzero(hand.max(1) > 1.e-7)
        descent = phase[lo:hi] == 1
        contact = np.flatnonzero(descent & (hand.max(1) > 1.e-7))
        return dict(start=lo, end=hi, planning_ms=plans[k]['planning_ms'],
                    approach_mm=float(drift[lo+1:hi+1][phase[lo:hi] == 0].max()),
                    descend_mm=float(drift[lo+1:hi+1][descent].max()) if descent.any() else None,
                    descent_ns=float(hand[descent].sum(dtype=float)),
                    descent_body_ns=hand[descent].sum(0, dtype=float).tolist(),
                    hand_first_tick=lo+1+int(first[0]) if len(first) else None,
                    descent_contact_tick=lo+1+int(contact[0]) if len(contact) else None,
                    first_breach_tick=at, breach_phase=PHASES[phase[at-1]] if at is not None else None,
                    miss_mm=float(miss[hi]), endpoint_mm=drift[hi].tolist(),
                    peak_mm=float(trace.max()), cumulative_peak_mm=float(drift[:hi+1].max()),
                    tilt_deg=inclination[lo:hi+1].max(0).tolist(),
                    paddle_Ns=float(z['paddle'][lo:hi].sum(dtype=float)))

    for k, s in enumerate(strokes):
        lo, hi = map(int, ticks[k:k+2])
        p = phase[lo:hi]
        def begin(code):
            return lo + int(np.flatnonzero(p == code)[0])
        push, lift, park = map(begin, (2, 3, 4))
        s.update(interval(k, lo, hi))
        s.update(push_start=push, lift_start=lift,
                 through_push_mm=float(drift[lo:lift+1].max()),
                 lift_mm=float(drift[lift:park+1].max()),
                 tcp_start_error_mm=float(1000.*np.linalg.norm(z['tcp'][push, :2]-z['actions'][k, :2])),
                 tcp_end_error_mm=float(1000.*np.linalg.norm(z['tcp'][lift, :2]-z['actions'][k, 2:4])))
    row.update(strokes=strokes, abort_ticks=total-int(ticks[-1]), abort=None)
    if row['abort_ticks']:
        row['abort'] = interval(len(strokes), int(ticks[-1]), total)
        # Last action boundary precedes the abort. Score the state after the retreat.
        final = float(miss[-1])
        endpoint = max(row['max_endpoint_mm'], float(drift[-1].max()))
        row.update(final_mm=final, success=final <= 10. and row['peak_mm'] <= 20.,
                   max_endpoint_mm=endpoint, endpoint_success=final <= 10. and endpoint <= 20.,
                   near_miss=10. < final <= 20.,
                   left_goal=final > 10. and any(s['miss_mm'] <= 10. for s in strokes))
    return row, transverse
