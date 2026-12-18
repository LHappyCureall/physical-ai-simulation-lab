"""Causal RGB-D restarts of the recursive world model.

Forecast poses, inferred properties, measured twists and prescribed forces are
the only inputs to the correction. Reference trajectories enter scoring later.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from constrained_lab.model import load
from constrained_lab.vision import _clearance
from object_lab.model import CENTER, WIDTH
from object_lab.observations import digest, observe, schedule
from pose_lab.geometry import CELL, HEIGHT, HZ
from pose_lab.push import orient
from pose_lab.representation import STRIDE
from pose_lab.score import distance, metrics, project, window
from spatial_lab import vision as legacy
from spatial_lab.vision import _advance, _spin_prior
from unified_lab.arm_score import _scan_errors
from unified_lab.shapes import catalog, offsets


def _extent(direction, rotations, layout):
    """Support distances of every compound along directed pair normals."""
    local = direction@rotations
    centers = np.stack([(local[:, i, :, :2]@xy.T).max(-1)
                        for i, xy in enumerate(layout)], axis=1)
    return centers+abs(local)@np.array([CELL, CELL, HEIGHT])*.5


def _swept_contact(previous, current, layout, active):
    """Estimate contact risk from the swept centres and endpoint orientations.

    The closest-approach plane supplies a conservative heuristic for rotating
    concave solids. No later sample or recorded contact is consulted.
    """
    def pairs(p):
        return p[:, None, :, :3]-p[:, :, None, :3]

    start = pairs(previous)
    step = pairs(current)-start
    length2 = np.sum(step*step, -1)
    u = np.clip(-np.sum(start*step, -1)/np.maximum(length2, 1.e-12), 0., 1.)
    nearest = start+step*u[..., None]
    dist = np.linalg.norm(nearest, axis=-1)
    # At an exact centre crossing, resolve the normal along the approach.
    axis = np.where((dist < 1.e-9)[..., None], step, nearest)
    normal = axis/np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1.e-9)
    radius = np.maximum(_extent(normal, orient(previous), layout),
                        _extent(normal, orient(current), layout))
    gap = dist-radius-radius.swapaxes(1, 2)
    # A resting pair should not release the static prior from mere proximity.
    moving = np.clip(np.sqrt(length2)/.035, 0., 1.)
    mobile = active[:, None, :] | active[:, :, None]
    touch = np.clip((.010-gap)/.012, 0., 1.)
    return (moving*touch*mobile).max(-1)


def _ballistic(start, force, z, bins):
    """Short free-flight prior, at the same 120 Hz as the central commands."""
    mass = CENTER[0]+WIDTH[0]*np.clip(z[..., 0], -1, 1)
    acceleration = force[:, :bins*STRIDE]/mass[:, None, :, None]
    acceleration[..., 2] -= 9.81
    v = start[:, None, :, 7:10]+np.cumsum(acceleration, axis=1)/HZ
    p = start[:, None, :, :3]+np.cumsum(v, axis=1)/HZ
    return p[:, STRIDE-1::STRIDE]


def feedback(start, raw, force, layout, z):
    """Use measured motion until the model predicts a contact transition.

    Free-flight and angular extrapolation last at most 200 ms. Measured rest
    persists until a likely impact or command. Confidence scales are heuristic.
    """
    b, length, n = raw.shape[:3]
    if (raw.shape != (b, length, n, 7) or force.shape != (b, length*STRIDE, n, 3)
            or z.shape != (b, n, 8) or not length):
        raise ValueError('Inconsistent pose, control or identification dimensions')
    short = min(length, 2)
    prior, supported = _spin_prior(start, force, layout, z, short)
    ballistic = _ballistic(start, force, z, short)
    initial = orient(start)
    impulse = np.abs(force).reshape(b, length, STRIDE, n, 3).sum((2, 4))/HZ
    driven = np.cumsum(impulse, axis=1) > .001
    slow = np.linalg.norm(start[..., 10:13], axis=-1) < .35
    rest = supported & slow & (np.linalg.norm(start[..., 7:10], axis=-1) < .04)
    result = raw.astype(float, copy=True)
    previous, contact = start, np.zeros((b, n))
    airborne = ~supported
    for j in range(length):
        prediction = raw[:, j]
        active = ~rest | driven[:, j] | (contact > .5)
        contact = np.maximum(contact, _swept_contact(previous, prediction, layout, active))
        previous = prediction
        quiet = rest & ~driven[:, j]
        # Project a short measured spin with the scanned inertia tensor and
        # support-dependent yaw braking. Downweight large angular innovations.
        model = orient(prediction)
        base = initial
        if j < short:
            base = np.where(slow[..., None, None], initial, prior[:, j])
        residual = Rotation.from_matrix((model@base.swapaxes(-1, -2)).reshape(-1, 3, 3))
        angle = residual.as_rotvec().reshape(b, n, 3)
        if j < short:
            weight = (.2+.55*contact)/(1.+np.sum(angle*angle, axis=-1))
            weight = np.where(slow, 0., weight)
            airborne &= _clearance(ballistic[:, j], prior[:, j], layout) > .003
            delta = ballistic[:, j]-prediction[..., :3]
            trust = airborne*(1.-contact)/(1.+np.sum(delta*delta, axis=-1)/.05**2)
            result[:, j, :, :3] += delta*trust[..., None]
        else:
            weight = np.where(quiet, contact, 1.)
        R = _advance(base, angle*weight[..., None])
        result[:, j, :, 3:7] = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(b, n, 4)
        drift = prediction[..., :3]-start[..., :3]
        lock = quiet*(1.-contact**2)*np.exp(-np.sum(drift*drift, axis=-1)/.05**2)
        result[:, j, :, :3] -= drift*lock[..., None]
    return project(result, layout)


def refreshed(initial, force, layout, models, z, updates, hz):
    """Score each boundary before accepting its measurement for later targets.

    A rejected burst extends the current forecast. Equal-length segments can
    be evaluated together without restarting from model outputs or truth.
    """
    from .model import forecast

    b, steps, count = force.shape[:3]
    if hz not in (1, 5):
        raise ValueError('Expected 1 or 5 Hz visual updates')
    period = HZ//hz
    if (steps % period or period % STRIDE or initial.shape != (b, count, 13)
            or updates.shape != (b, steps//period-1, count, 13)
            or z.shape != (b, count, 8) or len(layout) != count):
        raise ValueError('Incomplete burst schedule or object features')
    groups = {}
    for i in range(b):
        valid = np.flatnonzero(np.isfinite(updates[i]).all((1, 2)))
        edges = np.r_[0, (valid+1)*period, steps]
        for start, end in zip(edges[:-1], edges[1:]):
            state = initial[i] if start == 0 else updates[i, start//period-1]
            groups.setdefault(end-start, []).append((i, start, end, state))

    raw = np.empty((b, steps//STRIDE, count, 7))
    hold = np.empty_like(raw)
    corrected = np.empty_like(raw)
    for records in groups.values():
        s = np.stack([entry[3] for entry in records])
        f = np.stack([force[i, start:end] for i, start, end, _ in records])
        context = np.stack([z[i] for i, *_ in records])
        poses = forecast(s, f, layout, models, context)
        adjusted = feedback(s, poses, f, layout, context)
        for j, (i, start, end, state) in enumerate(records):
            target = np.s_[i, start//STRIDE:end//STRIDE]
            raw[target] = poses[j]
            corrected[target] = adjusted[j]
            hold[target] = state[:, :7]
    return dict(raw=raw, feedback=corrected, hold=hold)


def trajectories(src, w, z, key='r23five'):
    """Return method arrays [world, time, object, XYZ+XYZW] excluding t=0.

    The initial state is separate. valid[i, j] controls only times strictly
    after (j+1)/5 seconds in world i. samples are the per-pixel pose fits.

    All models get the prescribed initial state and force schedule. The same
    object-identification features are retained across measurement updates.
    Recorded motion, shape IDs and contacts are opened for scoring only.
    """
    from .model import forecast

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
        initial, force = data['state0'][:8], data['force'][:8]
    b, steps, count = force.shape[:3]
    z = np.asarray(z)
    if (b != 8 or z.shape != (b, count, 8) or not np.isfinite(z).all()
            or not np.isfinite(initial).all() or not np.isfinite(force).all()):
        raise ValueError('Expected eight finite, identified worlds')
    layout, ticks, samples, updates = observe(camera, sha, steps)
    if not np.array_equal(ticks, schedule(steps, 5)) or len(layout) != count:
        raise ValueError('Expected 5 Hz RGB-D for all recorded objects')
    baseline = load(Path(__file__).resolve().parents[1]/'reference/spatial/model/weights.npz')
    previous = legacy.refreshed(initial, force, layout, baseline, z, updates, 5)
    predictions = {
        'v22_feedback_5hz': previous['feedback'],
        'open': forecast(initial, force, layout, w, z),
    }
    valid = np.isfinite(updates).all((2, 3))
    for hz, selected in ((1, updates[:, 4::5]), (5, updates)):
        estimates = refreshed(initial, force, layout, w, z, selected, hz)
        predictions.update({f'{method}_{hz}hz': p for method, p in estimates.items()})

    return dict(predictions=predictions, initial=initial, layout=layout, valid=valid,
                ticks=ticks, samples=samples, steps=steps, sha=sha, camera_sha=camera_sha)


def evaluate(src, w, z, key='r23five'):
    """Compare all forecasts on the same frames, contacts and visual updates."""
    replay = trajectories(src, w, z, key)
    predictions, initial = replay['predictions'], replay['initial']
    layout, valid, steps = replay['layout'], replay['valid'], replay['steps']
    ticks, samples = replay['ticks'], replay['samples']
    b, count = initial.shape[:2]
    with np.load(src/f'{key}.npz', allow_pickle=False) as data:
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
    return dict(split=key, worlds=b, objects=count, seconds=steps/HZ,
                source_sha256=replay['sha'], camera_sha256=replay['camera_sha'],
                post_worlds=len(first[0]), repeat_worlds=len(repeated[0]),
                accepted=int(valid.sum()), scheduled=int(valid.size),
                accepted_1hz=int(valid[:, 4::5].sum()), scheduled_1hz=int(valid[:, 4::5].size),
                observed=int(observed.sum()), total=int(observed.size),
                xyz_mm=xyz_mm, angle_deg=angle_deg, within_3mm_5deg=accurate,
                scan=_scan_errors(layout, reference), methods=methods)
