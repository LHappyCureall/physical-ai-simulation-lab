"""Reconstruct the V144 brake, nominal steering and actual offsets from RGB-D."""
import numpy as np

from focus_lab.score_trace import (reconstruct, probe, checks, schedule, inherited_shift,
                                   visibility, frequency, _pose_error, view)
from pivot_lab.score import select_servo as inherited


def event_match(events, recorded, label):
    """Numerical fields are in mm. Require exact branch decisions and sample ticks."""
    if len(events) != len(recorded):
        raise ValueError('Missing brake sample at '+label)
    for observed, logged in zip(events, recorded, strict=True):
        if set(observed) != set(logged):
            raise ValueError('Brake event fields differ at '+label)
        for key in observed:
            if key in ('forecast_mm','drift_mm','trim_mm'):
                if not np.isclose(observed[key], logged[key], atol=1.e-5, rtol=0.):
                    raise ValueError(f'Brake estimate differs at {label} {key}')
            elif observed[key] != logged[key]:
                raise ValueError(f'Brake decision differs at {label} {key}')


def feedback(z, log, poses, metrics, observed):
    from .planner import select_servo
    plans, delta = log['plans'], z['servo_delta']
    if len(log['events']) != len(z['actions']) or len(delta) != len(poses):
        raise ValueError('Incomplete event or correction log')
    if len(delta) and (delta.shape != (len(poses), 2) or not np.isfinite(delta).all()
                       or np.any(np.linalg.norm(delta, axis=1) > .01000001)):
        raise ValueError('Invalid servo correction')
    if any(p['requested_hz'] != 0. for p in plans[len(z['actions']):]):
        raise ValueError('Unexpected feedback on a stop')
    frames = []
    for k, cmd in enumerate(z['actions']):
        plan = plans[k]
        policy = select_servo(log['mode'], k, plan)
        if plan['requested_hz'] != frequency(policy):
            raise ValueError('Requested feedback frequency differs from policy')
        if policy is None:
            if log['events'][k]:
                raise ValueError('Brake sample on an unobserved action')
            continue
        nominal, base = select_servo('v140', k, plan), inherited('v128', k, plan)
        if not frequency(nominal) == frequency(policy) == frequency(base):
            raise ValueError('Mismatched steering comparison rates')
        desired = np.zeros(2)
        for local, t in schedule(z, k, cmd, policy):
            j = len(frames)
            if j >= len(poses) or z['servo_ticks'][j] != t:
                raise ValueError('Wrong feedback tick')
            pose = poses[j]
            args = (pose, observed[k], observed[0], z['goal'], cmd,
                    np.asarray(plan['predicted'][0]), local, desired)
            # Both controls receive the preceding executed request. Neither is
            # advanced along an unobserved hypothetical physical trajectory.
            original = base.feedback(*args)
            prior = nominal.feedback(*args)
            desired = policy.feedback(*args)
            np.testing.assert_allclose(desired, delta[j], atol=1.e-8, rtol=0.)
            shift = inherited_shift(cmd, prior, delta[j])
            error = _pose_error(pose[:1], z['state'][t,:1,:7])
            drift = np.linalg.norm(z['state'][t,1:,:2].astype(float)-z['state'][0,1:,:2], axis=1)
            seen = view.valid(pose)[1:]
            u = cmd[2:4]-cmd[:2]
            u /= np.linalg.norm(u)
            radial = 1000.*np.linalg.norm(pose[1:,:2]-observed[0,1:,:2],axis=1)
            frames.append(dict(stroke=k, tick=t, local=local, ms=float(z['servo_ms'][j]),
                               hz=plan['requested_hz'], lift=bool(z['phase'][t] == 3),
                               correction_mm=float(1000.*np.linalg.norm(delta[j])),
                               physical_mm=float(1000.*drift.max()), neighbor_poses=int(seen.sum()),
                               radial_mm=[float(x) if valid else None for x,valid in zip(radial,seen)],
                               prior_along_mm=float(1000.*(u@prior)),
                               prior_side_mm=float(1000.*(np.array([-u[1],u[0]])@prior)),
                               trim_mm=shift['fine_along_mm'], side_mm=shift['fine_left_mm'],
                               target_xyz_mm=float(error[0, 0]) if len(error) else None,
                               target_deg=float(error[0, 1]) if len(error) else None,
                               **inherited_shift(cmd, prior, original),
                               **visibility(z, 'servo', j, pose, metrics[j])))
        event_match(getattr(policy, 'events', []), log['events'][k], f'push {k+1}')
    if len(frames) != len(poses):
        raise ValueError('Unmatched feedback request')
    return frames


def sensing(z, log, scan):
    if log['shared_probe'] is not True:
        raise ValueError('Unshared first push')
    observed, pre, servo, metrics = reconstruct(z, log['mode'], scan)
    errors = _pose_error(observed, z['state'][z['ticks'], :, :7])
    starts = 1000.*np.linalg.norm(observed[:-1,1:,:2]-observed[0,1:,:2],axis=2)
    return dict(seen_start_mm=starts.tolist(), valid_poses=len(errors), expected_poses=3*len(observed),
                mean_pose_xyz_mm=float(errors[:, 0].mean()) if len(errors) else None,
                mean_pose_deg=float(errors[:, 1].mean()) if len(errors) else None,
                probe=probe(z, scan, log['mode'], observed, metrics['probe_mm']),
                preflight=checks(z, log, observed, pre, metrics['pre']),
                servo=feedback(z, log, servo, metrics['servo'], observed))
