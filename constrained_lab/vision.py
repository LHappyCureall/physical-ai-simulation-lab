"""Causal RGB-D rotation feedback for the five-body benchmark.

The measured angular velocity is expressed in world axes. The correction uses
the scanned support geometry and predicted contacts, never measured impulses.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from object_lab import visual_score as legacy
from object_lab.model import forecast as old_forecast
from object_lab.observations import digest, observe, schedule
from object_lab.planner import load_models
from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from pose_lab.push import orient
from pose_lab.representation import STRIDE
from pose_lab.score import distance, metrics, project, window
from unified_lab.arm_score import _scan_errors
from unified_lab.shapes import catalog, offsets


def _clearance(position, rotations, layout):
    """Lowest point of each rotated compound above the table, in metres."""
    low = np.stack([(rotations[..., i, 2, :2]@tile.T).min(-1)
                    for i, tile in enumerate(layout)], -1)
    radius = abs(rotations[..., 2, :])@np.array([CELL, CELL, HEIGHT])*.5
    return position[..., 2]-FLOOR+low-radius


def _turn(q, vector):
    """Left-compose a world rotation vector with an array of XYZW poses."""
    step = Rotation.from_rotvec(vector.reshape(-1, 3))
    return (step*Rotation.from_quat(q.reshape(-1, 4))).as_quat().reshape(q.shape)


def _flight(s, layout, spin):
    """First table intersection of a freely spinning body over 200 ms."""
    base = s[..., 3:7]
    hit = np.full(s.shape[:2], .2)
    for tick in range(1, 25):
        t = tick/HZ
        q = _turn(base, t*spin)
        rotations = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*hit.shape, 3, 3)
        pos = s[..., :3]+s[..., 7:10]*t
        pos[..., 2] -= .5*9.81*t*t
        hit = np.where((_clearance(pos, rotations, layout) <= 0.) & (t < hit), t, hit)
    return hit


def feedback(start, raw, extras, force, layout):
    """Fuse measured world spin and a model forecast, then enforce support.

    The contact head predicts risk over successive 100 ms bins. Planar RMS
    scales confidence relative to a 25 mm error. The 0.35 rad/s deadband,
    60 rad/s² friction approximation and blend coefficients are heuristics.
    Gates use only outputs and prescribed forces through the current bin.
    """
    pose = raw.copy()
    rms, prob = np.asarray(extras['rms']), np.asarray(extras['prob'])
    b, length, n = raw.shape[:3]
    if rms.shape != (b, length, n) or prob.shape != (b, length, n, n):
        raise ValueError('Expected per-object RMS and pair probabilities')
    impulse = abs(force).reshape(b, length, STRIDE, n, 3).sum((2, 4))/HZ
    driven = np.cumsum(impulse, axis=1) > .001
    risk = np.maximum.accumulate(np.maximum(prob.max(-1), prob.max(-2)), axis=1)
    q = start[..., 3:7]
    r = orient(start)
    gap = _clearance(start[..., :3], r, layout)
    supported = (gap <= .002) & (start[..., 9] < .2)
    flat = abs(r[..., 2, :]).max(-1) > .998
    spin = start[..., 10:13]
    speed = np.linalg.norm(spin, axis=-1)
    static = supported & (speed < .35) & (np.linalg.norm(start[..., 7:10], axis=-1) < .05)
    impact = _flight(start, layout, spin)
    for j in range(length):
        t = (j+1)*STRIDE/HZ
        confidence = 1./(1.+(rms[:, j]/.025)**2)
        contact = np.clip(risk[:, j], 0., 1.)
        if j < 2:
            # A supporting face resists pitch and roll. Tangential spin
            # decelerates with an approximate frictional torque about z.
            tilt = np.where(flat, 0., .022)
            stop = np.clip(abs(spin[..., 2])/60., .01, .16)
            dt = np.minimum(stop, t)
            yaw = dt*(1.-.5*dt/stop)
            ground = np.stack((tilt, tilt, yaw), -1)
            flying = np.minimum(t, impact+.01)
            duration = np.where(supported[..., None], ground, flying[..., None])
            duration *= (1.-.45*contact[..., None])
            vector = np.where((speed < .35)[..., None], 0., spin*duration)
            measured = _turn(q, vector)
            mix = confidence*(.45+.2*contact)
            mix = np.where(speed < .35, 0., mix)
        else:
            # No long extrapolation of a stale twist. Preserve a resting
            # orientation until a prescribed push or predicted collision.
            measured = q
            mix = np.where(static & ~driven[:, j], contact, 1.)
        a = Rotation.from_quat(measured.reshape(-1, 4))
        delta = Rotation.from_quat(raw[:, j, :, 3:7].reshape(-1, 4))*a.inv()
        pose[:, j, :, 3:7] = _turn(measured, delta.as_rotvec().reshape(b, n, 3)*mix[..., None])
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
    inertial, hold = np.empty_like(raw), np.empty_like(raw)
    corrected = np.empty_like(raw)
    for records in groups.values():
        s = np.stack([entry[3] for entry in records])
        f = np.stack([force[i, start:end] for i, start, end, _ in records])
        context = np.stack([z[i] for i, *_ in records])
        poses, extras = forecast(s, f, layout, models, context)
        stable = project(legacy.stabilize(s, poses, layout), layout)
        adjusted = feedback(s, poses, extras, f, layout)
        for j, (i, start, end, state) in enumerate(records):
            target = np.s_[i, start//STRIDE:end//STRIDE]
            raw[target] = poses[j]
            inertial[target] = stable[j]
            corrected[target] = adjusted[j]
            hold[target] = state[:, :7]
    return dict(raw=raw, inertial=inertial, feedback=corrected, hold=hold)


def trajectories(src, w, z, key='c19five'):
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
    baseline = load_models(Path(__file__).resolve().parents[1]/'reference/objects/model/weights.npz')
    # Preserve the published V18 baseline, including its original z values.
    previous = legacy.refreshed(initial, force, layout, baseline, z, updates, 5)
    predictions = {
        'v18_open': old_forecast(initial, force, layout, baseline, z)[0],
        'v18_inertial_5hz': previous['inertial'],
        'open': forecast(initial, force, layout, w, z)[0],
    }
    valid = np.isfinite(updates).all((2, 3))
    for hz, selected in ((1, updates[:, 4::5]), (5, updates)):
        estimates = refreshed(initial, force, layout, w, z, selected, hz)
        predictions.update({f'{method}_{hz}hz': p for method, p in estimates.items()})

    return dict(predictions=predictions, initial=initial, layout=layout, valid=valid,
                ticks=ticks, samples=samples, steps=steps, sha=sha, camera_sha=camera_sha)


def evaluate(src, w, z, key='c19five'):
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
