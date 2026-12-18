"""Causal spatial momentum and RGB-D support feedback for the five-body replay."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from constrained_lab import vision as legacy
from constrained_lab.model import forecast as old_forecast, load
from constrained_lab.vision import _clearance
from object_lab.model import CENTER, WIDTH
from object_lab.observations import digest, observe, schedule
from pose_lab.geometry import CELL, HEIGHT, HZ
from pose_lab.push import orient
from pose_lab.representation import STRIDE
from pose_lab.score import distance, metrics, project, window
from unified_lab.arm_score import _scan_errors
from unified_lab.shapes import catalog, offsets


def inertia(layout):
    """Body inertia per unit mass about each scanned volume centroid."""
    out = []
    for cells in layout:
        offset = cells-cells.mean(0)
        covariance = np.diag(np.square([CELL, CELL, HEIGHT])/12.)
        covariance[:2, :2] += offset.T@offset/len(cells)
        out.append(np.eye(3)*np.trace(covariance)-covariance)
    return np.stack(out)


def _world(R, tensor, vector):
    """Apply a body-frame tensor to a vector in world coordinates."""
    return (R@(tensor@(R.swapaxes(-1, -2)@vector[..., None])))[..., 0]


def _advance(R, vector):
    delta = Rotation.from_rotvec(vector.reshape(-1, 3)).as_matrix().reshape(R.shape)
    return delta@R


def free_step(R, momentum, inverse, dt):
    """Explicit Lie midpoint step at fixed spatial angular momentum per kg."""
    half = _advance(R, _world(R, inverse, momentum)*(.5*dt))
    return _advance(R, _world(half, inverse, momentum)*dt)


def _spin_prior(start, force, layout, z, steps):
    """Two forecast bins at most. Stop free flight on the first support hit.

    Propagate the centroid under gravity and the commanded central forces.
    The friction phase estimates yaw braking from radius of gyration with
    a short settling time for a tipped object. There is no contact oracle.
    """
    R = orient(start)
    tensor = inertia(layout)
    inverse = np.linalg.inv(tensor)
    spin = start[..., 10:13]
    momentum = _world(R, tensor, spin)
    mass, friction = np.moveaxis(CENTER+WIDTH*np.clip(z[..., :2], -1, 1), -1, 0)
    gap = _clearance(start[..., :3], R, layout)
    grounded = (gap <= .002) & (start[..., 9] < .2)
    impact = np.where(grounded, 0., np.inf)
    position, vz = start[..., :3].astype(float), start[..., 9].astype(float)
    dt = 1./HZ
    out = []
    for j in range(steps*STRIDE):
        a = force[:, j, :, 2]/mass-9.81
        position[..., 2] += (vz+.5*dt*a)*dt
        vz += a*dt
        flying = ~np.isfinite(impact)
        advanced = free_step(R, momentum, inverse, dt)
        R = np.where(flying[..., None, None], advanced, R)
        hit = flying & (_clearance(position, R, layout) <= 0.)
        impact[hit] = (j+1)*dt
        if (j+1) % STRIDE:
            continue
        elapsed = np.maximum((j+1)*dt-impact, 0.)
        omega = _world(R, inverse, momentum)
        # Izz / m gives a squared length. Uniform sliding friction at this
        # effective radius yields angular deceleration mu*g / radius.
        radius = np.sqrt(_world(R, tensor, np.array([0., 0., 1.]))[..., 2])
        braking = 9.81*friction/radius
        stop = np.minimum(abs(omega[..., 2])/braking, .16)
        duration = np.minimum(stop, elapsed)
        yaw = duration*(1.-.5*duration/np.maximum(stop, 1.e-9))
        flat = abs(R[..., 2, :]).max(-1) > .998
        tilt = np.minimum(elapsed, np.where(flat, 0., .018))
        result = _advance(R, omega*np.stack((tilt, tilt, yaw), axis=-1))
        out.append(result)
    return np.stack(out, axis=1), grounded


def feedback(start, raw, extras, force, layout, z):
    """Blend inertial and learned rotations along SO(3) geodesics.

    A calibrated planar RMS is a confidence proxy. Rest, braking and contact
    weights are heuristics fixed on the earlier five-body validation set.
    """
    b, length, n = raw.shape[:3]
    rms, prob = np.asarray(extras['rms']), np.asarray(extras['prob'])
    if (rms.shape != (b, length, n) or prob.shape != (b, length, n, n)
            or force.shape != (b, length*STRIDE, n, 3) or z.shape != (b, n, 8)):
        raise ValueError('Inconsistent shapes for confidence, contacts, controls or features')
    prior, supported = _spin_prior(start, force, layout, z, min(length, 2))
    impulse = abs(force).reshape(b, length, STRIDE, n, 3).sum((2, 4))/HZ
    driven = np.cumsum(impulse, axis=1) > .001
    risk = np.maximum.accumulate(np.maximum(prob.max(-1), prob.max(-2)), axis=1)
    slow = np.linalg.norm(start[..., 10:13], axis=-1) < .35
    rest = supported & slow & (np.linalg.norm(start[..., 7:10], axis=-1) < .04)
    initial = orient(start)
    pose = raw.copy()
    for j in range(length):
        contact = np.clip(risk[:, j], 0., 1.)
        confidence = 1./(1.+(rms[:, j]/.025)**2)
        quiet = rest & ~driven[:, j]
        if j < 2:
            base = np.where(slow[..., None, None], initial, prior[:, j])
            mix = np.where(slow, 0., confidence*(.2+.5*contact))
        else:
            base = initial
            mix = np.where(quiet, contact, 1.)
        learned = orient(raw[:, j])
        relative = learned@base.swapaxes(-1, -2)
        error = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(b, n, 3)
        R = _advance(base, mix[..., None]*error)
        pose[:, j, :, 3:7] = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(b, n, 4)
        # A static support resists small drift until a possible collision
        # or a prescribed force releases it. Large translations pass through.
        dx = raw[:, j, :, :3]-start[..., :3]
        lock = quiet*(1.-contact)**2*np.exp(-np.sum(dx*dx, axis=-1)/.03**2)
        pose[:, j, :, :3] -= dx*lock[..., None]
    return project(pose, layout)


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
        poses, extras = forecast(s, f, layout, models, context)
        adjusted = feedback(s, poses, extras, f, layout, context)
        for j, (i, start, end, state) in enumerate(records):
            target = np.s_[i, start//STRIDE:end//STRIDE]
            raw[target] = poses[j]
            corrected[target] = adjusted[j]
            hold[target] = state[:, :7]
    return dict(raw=raw, feedback=corrected, hold=hold)


def trajectories(src, w, z, key='s21five'):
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
    baseline = load(Path(__file__).resolve().parents[1]/'reference/constrained/model/weights.npz')
    previous = legacy.refreshed(initial, force, layout, baseline, z, updates, 5)
    predictions = {
        'v19_open': old_forecast(initial, force, layout, baseline, z)[0],
        'v19_feedback_5hz': previous['feedback'],
        'open': forecast(initial, force, layout, w, z)[0],
    }
    valid = np.isfinite(updates).all((2, 3))
    for hz, selected in ((1, updates[:, 4::5]), (5, updates)):
        estimates = refreshed(initial, force, layout, w, z, selected, hz)
        predictions.update({f'{method}_{hz}hz': p for method, p in estimates.items()
                            if hz == 5 or method != 'hold'})

    return dict(predictions=predictions, initial=initial, layout=layout, valid=valid,
                ticks=ticks, samples=samples, steps=steps, sha=sha, camera_sha=camera_sha)


def evaluate(src, w, z, key='s21five'):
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
