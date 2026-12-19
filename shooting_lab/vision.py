"""V31 causal RGB-D ensemble. Calibrate on a29five before scoring s31five."""
import json
from pathlib import Path

import numpy as np

from adjoint_lab.vision import impulse_gate
from coupled_lab.vision import correct_spin
from object_lab.model import free_sensor, identify
from object_lab.observations import digest, observe, schedule
from pose_lab.geometry import HZ
from pose_lab.representation import STRIDE
from pose_lab.score import distance, metrics, project, window
from recursive_lab.pack import WEIGHTS, load_weights
from unified_lab.arm_score import _scan_errors
from unified_lab.shapes import catalog, offsets


V29 = WEIGHTS.parents[2]/'adjoint/model/weights.npz'
CALIBRATION = 'a29five'
TEST = 's31five'
BRANCHES = ('v29_raw', 'v29_feedback', 'raw', 'feedback')
FIELDS = ('xyz_mm', 'angle_deg')
LEVEL = .9


def average(heads, layout):
    """Centroid and chordal quaternion means. Constrain to the table and walls."""
    stack = np.stack(heads, axis=-2).astype(float)
    q = stack[..., 3:7]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    _, axes = np.linalg.eigh(q.swapaxes(-1, -2)@q)
    pose = np.concatenate((stack[..., :3].mean(-2), axes[..., -1]), -1)
    return project(pose, layout)


def refreshed(initial, force, layout, w, old, z, updates, corrected, hz):
    """Predict through each boundary before accepting the next start.

    Missing camera states extend the previous forecast without truncation.
    Identical segment lengths are batched, separately for the two solvers.
    """
    from coupled_lab.model import forecast

    b, steps, count = force.shape[:3]
    if hz not in (1, 5):
        raise ValueError('Expected 1 or 5 Hz visual updates')
    period = HZ//hz
    if (steps % period or period % STRIDE or initial.shape != (b, count, 13)
            or updates.shape != (b, steps//period-1, count, 13)
            or z.shape != (b, count, 8) or len(layout) != count
            or corrected.shape != updates.shape):
        raise ValueError('Inconsistent capture, burst state or feature dimensions')
    valid = np.isfinite(updates).all((2, 3))
    if (not np.array_equal(valid, np.isfinite(corrected).all((2, 3)))
            or not np.array_equal(updates[..., :7], corrected[..., :7], equal_nan=True)):
        raise ValueError('The gate cannot change acceptance or pose')
    groups = {}
    for i in range(b):
        edges = np.r_[0, (np.flatnonzero(valid[i])+1)*period, steps]
        for start, stop in zip(edges[:-1], edges[1:]):
            groups.setdefault(stop-start, []).append((i, start))
    result = {k: np.empty((b, steps//STRIDE, count, 7))
              for k in (*BRANCHES, 'hold')}
    for span, cases in groups.items():
        i, start = np.array(cases).T
        state = initial[i].astype(float)
        refresh = start > 0
        take = np.s_[i[refresh], start[refresh]//period-1]
        state[refresh] = updates[take]
        adjusted = state.copy()
        adjusted[refresh] = corrected[take]
        f = force[i[:, None], start[:, None]+np.arange(span)]
        target = np.s_[i[:, None], start[:, None]//STRIDE+np.arange(span//STRIDE)]
        result['hold'][target] = state[:, None, :, :7]
        context = z[i]

        def changed(weights, initial_result, starts):
            # Reuse the exact unmodified forecast when the gate falls back.
            changed_rows = np.any(starts != state, axis=(1, 2))
            output = initial_result.copy()
            if changed_rows.any():
                output[changed_rows] = forecast(starts[changed_rows], f[changed_rows], layout,
                                                weights, context[changed_rows], mode='adaptive')
            return output

        previous = forecast(state, f, layout, old, context, mode='adaptive')
        direct = forecast(state, f, layout, w, context, mode='adaptive')
        result['v29_raw'][target] = previous
        result['v29_feedback'][target] = changed(old, previous, adjusted)
        result['raw'][target] = direct
        result['feedback'][target] = changed(w, direct, adjusted)
    result['ensemble'] = average([result[k] for k in BRANCHES], layout)
    return result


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
        predictions['v29_open'] = forecast(initial, force, layout, old, z, mode='adaptive')
        predictions['open'] = forecast(initial, force, layout, w, z, mode='adaptive')
    valid = np.isfinite(updates).all((2, 3))
    spin = correct_spin(samples, updates, layout)
    corrected, applied = impulse_gate(samples, updates, spin, layout, force, z)
    delta = np.linalg.norm(corrected[..., 10:13]-updates[..., 10:13], axis=-1)
    dv = np.linalg.norm(corrected[..., 7:10]-updates[..., 7:10], axis=-1)
    stats = {}
    for hz, sl in ((1, slice(4, None, 5)), (5, slice(None))):
        name = f'{hz}hz'
        methods = refreshed(initial, force, layout, w, old, z, updates[:, sl], corrected[:, sl], hz)
        predictions.update({f'{method}_{name}': p for method, p in methods.items()})
        change = delta[:, sl][valid[:, sl]]
        speed = dv[:, sl][valid[:, sl]]
        stats[name] = dict(body_updates=int(change.size), adjusted=int((change > 1.e-8).sum()),
                           impulses=int(applied[:, sl].sum()), velocity_updates=int((speed > 1.e-8).sum()),
                           mean_change_m_s=float(speed.mean()) if speed.size else None,
                           mean_change_rad_s=float(change.mean()) if change.size else None)

    return dict(predictions=predictions, initial=initial, layout=layout, valid=valid,
                ticks=ticks, samples=samples, steps=steps, sha=sha, camera_sha=camera_sha,
                spin=stats, change=delta, dv=dv, applied=applied)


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


def _quantile(values):
    values = np.asarray(values).ravel()
    if not values.size or not np.isfinite(values).all():
        raise ValueError('Expected nonempty finite calibration scores')
    k = min(values.size, int(np.ceil(LEVEL*(values.size+1))))
    return float(np.partition(values, k-1)[k-1])


def fit(predictions, truth):
    """Fit marginal upper-error multipliers on the earlier RGB-D task only."""
    calibration = {}
    for hz in (1, 5):
        scale, active = scales(predictions, hz)
        for key in (*BRANCHES, 'ensemble'):
            name = f'{key}_{hz}hz'
            calibration[name] = {}
            for field, size, error in zip(FIELDS, scale, distance(predictions[name], truth)):
                ratio = error/size
                # In a sparse stratum pool all calibration targets at this rate.
                def cutoff(mask):
                    return _quantile(ratio[mask] if mask.sum() >= 100 else ratio)

                calibration[name][field] = dict(
                    count=int(error.size), active_count=int(active.sum()),
                    active_multiplier=cutoff(active), quiet_multiplier=cutoff(~active),
                    constant_upper=_quantile(error))
    return calibration


def bounds(predictions, calibration):
    """Apply fixed multipliers. No measured test errors enter this function."""
    upper, activity = {}, {}
    for hz in (1, 5):
        scale, active = scales(predictions, hz)
        for key in (*BRANCHES, 'ensemble'):
            name = f'{key}_{hz}hz'
            activity[name] = active
            rows = []
            for field, size in zip(FIELDS, scale):
                q = calibration[name][field]
                value = size*np.where(active, q['active_multiplier'], q['quiet_multiplier'])
                rows.append(np.minimum(value, 180.) if field == 'angle_deg' else value)
            upper[name] = np.stack(rows, axis=-1)
    return upper, activity


def _disjoint(cal, test):
    if (cal['sha'] == test['sha'] or cal['camera_sha'] == test['camera_sha']
            or np.any(np.all(cal['initial'][:, None] == test['initial'][None], axis=(2, 3)))):
        raise ValueError('Overlapping calibration and evaluation worlds')


def trajectories(root):
    """Use both frozen models on a disjoint camera set, then the new worlds."""
    import torch

    torch.set_num_threads(1)
    root = Path(root)
    checkpoint = root/'model/weights.npz'
    w, old = load_weights(checkpoint), load_weights(V29)
    src = V29.parents[1]/'data'
    cal = _record(src, CALIBRATION, w, old)
    with np.load(src/f'{CALIBRATION}.npz', allow_pickle=False) as data:
        reference = data['state'][:8, STRIDE::STRIDE, :, :7]
    calibration = fit(cal['predictions'], reference)
    replay = _record(root/'data', TEST, w, old)
    _disjoint(cal, replay)
    upper, active = bounds(replay['predictions'], calibration)
    replay.update(model_sha256=digest(checkpoint), calibration=calibration, upper=upper,
                  active=active, cal_sha=cal['sha'], cal_camera_sha=cal['camera_sha'])
    return replay


def _coverage(error, upper, constant):
    if not error.size:
        return dict(count=0, coverage=None, mean_upper=None, mean_error=None, constant_coverage=None)
    return dict(count=int(error.size), coverage=float(np.mean(error <= upper)),
                mean_upper=float(upper.mean()), mean_error=float(error.mean()),
                constant_coverage=float(np.mean(error <= constant)))


def uncertainty(replay, truth, repeated):
    """Report each object at each scored time, including missed-burst gaps."""
    worlds, frame = repeated
    take = np.s_[worlds[:, None], frame[:, None]+np.arange(HZ//STRIDE)]
    methods = {}
    for name, limit in replay['upper'].items():
        errors = distance(replay['predictions'][name], truth)
        active = replay['active'][name]
        methods[name] = {}
        for i, (field, error) in enumerate(zip(FIELDS, errors)):
            q = replay['calibration'][name][field]
            constant, radius = q['constant_upper'], limit[..., i]
            row = _coverage(error, radius, constant)
            row.update(calibration=q, per_world_coverage=(error <= radius).mean((1, 2)).tolist(),
                       active=_coverage(error[active], radius[active], constant),
                       quiet=_coverage(error[~active], radius[~active], constant),
                       repeat=_coverage(error[take], radius[take], constant))
            methods[name][field] = row
    return dict(nominal=LEVEL, calibration_split=CALIBRATION, calibration_worlds=8,
                source_sha256=replay['cal_sha'], camera_sha256=replay['cal_camera_sha'],
                hypotheses=list(BRANCHES), methods=methods,
                unit='One body at one 10 Hz target. Each metric and camera rate is marginal.',
                scale='RMS disagreement, 10% motion and 0.5 mm or degree floor in quadrature.',
                strata='Active if ensemble moved over 2 mm or 2 degrees from last start. '
                       'Strata below 100 calibration targets use the pooled ratio.',
                limitation='Only eight calibration worlds. Samples within worlds are correlated. '
                           'Empirical coverage does not guarantee simultaneous or trajectory coverage.')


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
                  model_sha256=replay['model_sha256'], baseline_sha256=digest(V29),
                  encoder_sha256=digest(WEIGHTS), spin=replay['spin'],
                  uncertainty=uncertainty(replay, truth, repeated),
                  post_worlds=len(first[0]), repeat_worlds=len(repeated[0]),
                  accepted=int(valid.sum()), scheduled=int(valid.size),
                  accepted_1hz=int(valid[:, 4::5].sum()), scheduled_1hz=int(valid[:, 4::5].size),
                  observed=int(observed.sum()), total=int(observed.size),
                  xyz_mm=xyz_mm, angle_deg=angle_deg, within_3mm_5deg=accurate,
                  scan=_scan_errors(layout, reference), methods=methods)
    return (scores, replay) if return_replay else scores
