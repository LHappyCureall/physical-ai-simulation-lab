"""V33 causal RGB-D bias correction, calibrated on earlier S31FIVE worlds."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from adjoint_lab.vision import impulse_gate
from coupled_lab.vision import correct_spin
from object_lab.model import free_sensor, identify
from object_lab.observations import digest, observe, schedule
from pose_lab.geometry import HZ
from pose_lab.representation import STRIDE
from pose_lab.score import distance, metrics, project, window
from recursive_lab.pack import WEIGHTS, load_weights
from shooting_lab import vision as prior
from unified_lab.arm_score import _scan_errors
from unified_lab.shapes import catalog, offsets


V31 = WEIGHTS.parents[2]/'shooting/model/weights.npz'
CALIBRATION = 's31five'
TEST = 'f33five'
BRANCHES = ('v31_raw', 'v31_feedback', 'raw', 'feedback')
FIELDS = prior.FIELDS


def _rotations(poses):
    return Rotation.from_quat(poses[..., 3:7].reshape(-1, 4))


def _clip(vector, radius):
    length = np.linalg.norm(vector, axis=-1)
    return vector*np.minimum(1., radius/np.maximum(length, 1.e-12))[..., None]


def online(prediction, starts, updates, layout, hz):
    """Estimate a bounded, per-body world-frame translation and rotation bias.

    A segment ends at the instant of the next scheduled burst. Score that
    instant before incorporating the measurement. The target of the filter
    is the uncorrected gated model's error, not its own corrected residual.
    A missing observation discards the whole scene's history. Reacquisition
    starts a new interval without learning from the long-gap endpoint.
    """
    b, length, count = prediction.shape[:3]
    if hz not in (1, 5):
        raise ValueError('Expected 1 or 5 Hz visual updates')
    period = HZ//STRIDE//hz
    if (prediction.shape != (b, length, count, 7) or starts.shape != prediction.shape
            or length % period or updates.shape != (b, length//period-1, count, 13)
            or len(layout) != count):
        raise ValueError('Mismatched camera updates and predictions')
    # Independent XYZ and SO(3) residuals, both represented in world axes.
    xyz, rot = np.zeros((2, b, count, 3))
    valid = np.isfinite(updates).all((2, 3))
    tracked = np.ones(b, bool)
    out = prediction.astype(float, copy=True)
    amount = (np.arange(period)+1.)[None, :, None, None]/period
    accepted = large = lost = 0
    for start in range(0, length, period):
        stop = start+period
        base = prediction[:, start:stop]
        mm, deg = distance(base, starts[:, start:stop])
        # The reset is prefix-only: late motion cannot suppress earlier fixes.
        fast = np.maximum.accumulate((mm > 50.) | (deg > 35.), axis=1)
        # Never turn a static forecast into movement. Scale toward the
        # estimated endpoint bias and limit it to half the predicted motion.
        dx = _clip(xyz[:, None]*amount, .0005*mm)
        dr = _clip(rot[:, None]*amount, np.deg2rad(.5*deg))
        changed = ~fast & ((np.linalg.norm(dx, axis=-1) > 1.e-9)
                           | (np.linalg.norm(dr, axis=-1) > 1.e-9))
        adjusted = base.copy()
        adjusted[..., :3] += dx
        R = Rotation.from_rotvec(dr.reshape(-1, 3))*_rotations(base)
        adjusted[..., 3:] = R.as_quat().reshape(base.shape[:-1]+(4,))
        out[:, start:stop][changed] = project(adjusted, layout)[changed]
        if stop == length:
            break

        j = stop//period-1
        live = valid[:, j]
        lost += int((~live).sum())
        end = base[:, -1]
        sample = np.where(live[:, None, None], updates[:, j, :, :7], end)
        move, turn = distance(sample, starts[:, start])
        error_mm, error_deg = distance(sample, end)
        reset = (fast[:, -1] | (move > 50.) | (turn > 35.)
                 | (error_mm > 15.) | (error_deg > 15.))
        eligible = (live & tracked)[:, None]
        learn = eligible & ~reset
        large += int((eligible & reset).sum())
        accepted += int(learn.sum())
        tracked = live
        delta = sample[..., :3]-end[..., :3]
        spin = (_rotations(sample)*_rotations(end).inv()).as_rotvec().reshape(b, count, 3)
        # A residual smaller than expected registration noise decays the bias.
        delta[error_mm < .25] = 0.
        spin[error_deg < .25] = 0.
        xyz = np.where(learn[..., None], .65*xyz+.35*_clip(delta, .003), 0.)
        rot = np.where(learn[..., None], .65*rot+.35*_clip(spin, np.deg2rad(3.)), 0.)

    mm, deg = distance(out, prediction)
    summary = dict(body_updates=accepted, body_resets=large, lost_bursts=lost,
                   changed_body_frames=int(((mm > 1.e-5) | (deg > 1.e-5)).sum()),
                   mean_change_mm=float(mm.mean()), mean_change_deg=float(deg.mean()))
    return out, summary


def _record(src, key, w, old):
    """Read accepted camera bursts and probe features without using rollout truth."""
    from coupled_lab.model import forecast

    recording, camera = src/f'{key}.npz', src/f'{key}_camera.npz'
    sha, camera_sha = digest(recording), digest(camera)
    manifest = src/'atlas.json'
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding='utf8'))
        entry = meta['files'][camera.name]
        if (meta['smoke'] or meta['scan_only'] or meta['worlds'] != list(range(8))
                or entry['sha256'] != camera_sha or entry['source_sha256'] != sha):
            raise ValueError('Incomplete or altered camera recording')
    with np.load(recording, allow_pickle=False) as data:
        probe = free_sensor(data['probe_state'][:8], data['probe_force'][:8])
        initial, force = data['state0'][:8], data['force'][:8]
    b, steps, count = force.shape[:3]
    z = identify(probe, load_weights(WEIGHTS), count)
    if (b != 8 or z.shape != (b, count, 8) or not np.isfinite(z).all()
            or not np.isfinite(initial).all() or not np.isfinite(force).all()):
        raise ValueError('Expected eight finite, identified worlds')
    layout, ticks, samples, updates = observe(camera, sha, steps)
    if not np.array_equal(ticks, schedule(steps, 5)) or len(layout) != count:
        raise ValueError('Expected 5 Hz RGB-D for all recorded objects')
    predictions = {}
    if key == TEST:
        predictions['v31_open'] = forecast(initial, force, layout, old, z, mode='adaptive')
        predictions['open'] = forecast(initial, force, layout, w, z, mode='adaptive')
    valid = np.isfinite(updates).all((2, 3))
    spin = correct_spin(samples, updates, layout)
    corrected, applied = impulse_gate(samples, updates, spin, layout, force, z)
    delta = np.linalg.norm(corrected[..., 10:13]-updates[..., 10:13], axis=-1)
    dv = np.linalg.norm(corrected[..., 7:10]-updates[..., 7:10], axis=-1)
    stats, bias = {}, {}
    for hz, sl in ((1, slice(4, None, 5)), (5, slice(None))):
        name = f'{hz}hz'
        methods = prior.refreshed(initial, force, layout, w, old, z, updates[:, sl], corrected[:, sl], hz)
        # V31's reusable rollout routine names its old checkpoint 'v29'.
        methods['v31_raw'] = methods.pop('v29_raw')
        methods['v31_feedback'] = methods.pop('v29_feedback')
        methods['online'], bias[name] = online(methods['feedback'], methods['hold'],
                                               updates[:, sl], layout, hz)
        predictions.update({f'{method}_{name}': p for method, p in methods.items()})
        change = delta[:, sl][valid[:, sl]]
        speed = dv[:, sl][valid[:, sl]]
        stats[name] = dict(body_updates=int(change.size), adjusted=int((change > 1.e-8).sum()),
                           impulses=int(applied[:, sl].sum()), velocity_updates=int((speed > 1.e-8).sum()),
                           mean_change_m_s=float(speed.mean()) if speed.size else None,
                           mean_change_rad_s=float(change.mean()) if change.size else None)

    return dict(predictions=predictions, initial=initial, layout=layout, valid=valid,
                ticks=ticks, samples=samples, steps=steps, sha=sha, camera_sha=camera_sha,
                spin=stats, bias=bias)


def scales(predictions, hz):
    """Per-target ensemble spread with a floor for common-mode motion.

    Measure departure from the last accepted start, excluding any burst at
    the target itself. This avoids future contacts, observations and truth.
    """
    name = f'_{hz}hz'
    center = predictions['ensemble'+name]
    offsets = np.array([distance(predictions[k+name], center) for k in BRANCHES])
    motion = np.array(distance(center, predictions['hold'+name]))
    active = (motion[0] > 2.) | (motion[1] > 2.)
    # RMS disagreement, 10% movement allowance, 0.5 mm or 0.5 degree floor.
    scale = np.sqrt((offsets**2).mean(0)+(.1*motion)**2+.5**2)
    return scale, active


def fit(predictions, truth):
    """Fit marginal upper-error multipliers on the earlier RGB-D task only."""
    calibration = {}
    for hz in (1, 5):
        scale, active = scales(predictions, hz)
        for key in (*BRANCHES, 'ensemble', 'online'):
            name = f'{key}_{hz}hz'
            calibration[name] = {}
            for field, size, error in zip(FIELDS, scale, distance(predictions[name], truth)):
                ratio = error/size
                # In a sparse stratum pool all calibration targets at this rate.
                def cutoff(mask):
                    return prior._quantile(ratio[mask] if mask.sum() >= 100 else ratio)

                calibration[name][field] = dict(
                    count=int(error.size), active_count=int(active.sum()),
                    active_multiplier=cutoff(active), quiet_multiplier=cutoff(~active),
                    constant_upper=prior._quantile(error))
    return calibration


def bounds(predictions, calibration):
    """Apply fixed multipliers. No measured test errors enter this function."""
    upper, activity = {}, {}
    for hz in (1, 5):
        scale, active = scales(predictions, hz)
        for key in (*BRANCHES, 'ensemble', 'online'):
            name = f'{key}_{hz}hz'
            activity[name] = active
            rows = []
            for field, size in zip(FIELDS, scale):
                q = calibration[name][field]
                value = size*np.where(active, q['active_multiplier'], q['quiet_multiplier'])
                rows.append(np.minimum(value, 180.) if field == 'angle_deg' else value)
            upper[name] = np.stack(rows, axis=-1)
    return upper, activity


def trajectories(root):
    """Use both frozen models on a disjoint camera set, then the new worlds."""
    import torch

    torch.set_num_threads(1)
    root = Path(root)
    checkpoint = root/'model/weights.npz'
    w, old = load_weights(checkpoint), load_weights(V31)
    src = V31.parents[1]/'data'
    cal = _record(src, CALIBRATION, w, old)
    with np.load(src/f'{CALIBRATION}.npz', allow_pickle=False) as data:
        reference = data['state'][:8, STRIDE::STRIDE, :, :7]
    calibration = fit(cal['predictions'], reference)
    replay = _record(root/'data', TEST, w, old)
    prior._disjoint(cal, replay)
    upper, active = bounds(replay['predictions'], calibration)
    replay.update(model_sha256=digest(checkpoint), calibration=calibration, upper=upper,
                  active=active, cal_sha=cal['sha'], cal_camera_sha=cal['camera_sha'])
    return replay


def uncertainty(replay, truth, repeated):
    result = prior.uncertainty(replay, truth, repeated)
    result.update(calibration_split=CALIBRATION, hypotheses=list(BRANCHES))
    return result


def evaluate(root, *, return_replay=False):
    """Compare all forecasts on the same frames, contacts and visual updates."""
    src = Path(root)/'data'
    replay = trajectories(root)
    predictions, initial = replay['predictions'], replay['initial']
    layout, valid, steps = replay['layout'], replay['valid'], replay['steps']
    ticks, samples = replay['ticks'], replay['samples']
    b, count = initial.shape[:2]
    with np.load(src/f'{TEST}.npz', allow_pickle=False) as data:
        state, pair, ids = data['state'][:b], data['pair'][:b], data['ids'][:b]
    if (state.shape != (b, steps+1, count, 13) or pair.shape != (b, steps, count, count)
            or not np.isfinite(state).all() or not np.isfinite(pair).all()
            or not np.all(ids == ids[0])):
        raise ValueError('Inconsistent reference recordings')
    np.testing.assert_allclose(state[:, 0], initial, atol=3.e-6)
    np.testing.assert_array_equal(pair, pair.swapaxes(-1, -2))
    truth = state[:, STRIDE::STRIDE, :, :7]
    first, repeated = window(pair), window(pair, True)
    methods = {}
    for name, p in predictions.items():
        if p.shape != truth.shape or not np.isfinite(p).all():
            raise ValueError(f'Invalid predictions for {name}')
        methods[name] = metrics(p, truth, first, repeated, layout)
    observed = np.isfinite(samples).all(-1)
    if observed.any():
        d, a = distance(samples[observed], state[:, ticks][observed])
        xyz_mm, angle_deg = float(d.mean()), float(a.mean())
        accurate = int(((d < 3.) & (a < 5.)).sum())
    else:
        xyz_mm = angle_deg = None
        accurate = 0
    reference = [offsets(catalog()[j]) for j in ids[0]]
    scores = dict(split=TEST, worlds=b, objects=count, seconds=steps/HZ,
                  source_sha256=replay['sha'], camera_sha256=replay['camera_sha'],
                  model_sha256=replay['model_sha256'], baseline_sha256=digest(V31),
                  encoder_sha256=digest(WEIGHTS), spin=replay['spin'], bias=replay['bias'],
                  uncertainty=uncertainty(replay, truth, repeated),
                  post_worlds=len(first[0]), repeat_worlds=len(repeated[0]),
                  accepted=int(valid.sum()), scheduled=int(valid.size),
                  accepted_1hz=int(valid[:, 4::5].sum()), scheduled_1hz=int(valid[:, 4::5].size),
                  observed=int(observed.sum()), total=int(observed.size),
                  xyz_mm=xyz_mm, angle_deg=angle_deg, within_3mm_5deg=accurate,
                  scan=_scan_errors(layout, reference), methods=methods)
    return (scores, replay) if return_replay else scores
