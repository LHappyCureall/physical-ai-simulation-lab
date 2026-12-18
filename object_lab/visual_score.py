"""Causal markerless corrections of variable-count object forecasts."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from pose_lab.push import orient
from pose_lab.representation import STRIDE
from pose_lab.score import distance, metrics, window
from unified_lab.arm_score import _scan_errors
from unified_lab.shapes import catalog, offsets
from .model import forecast
from .observations import digest, observe, schedule


def stabilize(start, predicted, layout):
    """V16 short inertial rotation prior, generalized to N scanned footprints.

    Extrapolate measured spin for up to 200 ms and damp near predicted support
    contact. Clearance uses only the current pose and the scanned solid.
    """
    r = orient(start)
    low = np.stack([(r[:, i, 2, :2]@tile.T).min(-1) for i, tile in enumerate(layout)], 1)
    support = abs(r[:, :, 2])@np.array([CELL, CELL, HEIGHT])*.5
    clearance = np.maximum(0., start[:, :, 2]-FLOOR+low-support)
    vz = start[:, :, 9]
    time = (vz+np.sqrt(vz**2+2*9.81*clearance))/9.81
    spin = start[:, :, 10:13]
    speed = np.linalg.norm(spin, axis=-1)
    span = np.where(speed < .35, 0., np.where(clearance > .002, time+.015, .035))
    result = predicted.copy()
    base = Rotation.from_quat(start[..., 3:7].reshape(-1, 4))
    for j in range(min(2, predicted.shape[1])):
        dt = np.minimum((j+1)*STRIDE/HZ, span)
        change = Rotation.from_rotvec((spin*dt[..., None]).reshape(-1, 3))
        result[:, j, :, 3:] = (change*base).as_quat().reshape(*spin.shape[:2], 4)
    return result


def refreshed(initial, force, layout, models, z, updates, hz):
    """Score each boundary before accepting its measurement for later targets.

    A rejected burst extends the current forecast. Equal-length segments can
    be evaluated together without restarting from model outputs or truth.
    """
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
    for records in groups.values():
        s = np.stack([entry[3] for entry in records])
        f = np.stack([force[i, start:end] for i, start, end, _ in records])
        context = np.stack([z[i] for i, *_ in records])
        poses, _, _ = forecast(s, f, layout, models, context)
        stable = stabilize(s, poses, layout)
        for j, (i, start, end, state) in enumerate(records):
            target = np.s_[i, start//STRIDE:end//STRIDE]
            raw[target] = poses[j]
            inertial[target] = stable[j]
            hold[target] = state[:, :7]
    return dict(raw=raw, inertial=inertial, hold=hold)


def evaluate(src, models, z, key='test5'):
    """Compare open loop, pose hold, recurrent refresh and inertial refresh.

    All models get the prescribed initial state and force schedule. The same
    object-identification features are retained across measurement updates.
    Recorded motion, shape IDs and contacts are opened for scoring only.
    """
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
    predictions = {'open': forecast(initial, force, layout, models, z)[0]}
    valid = np.isfinite(updates).all((2, 3))
    for hz, selected in ((1, updates[:, 4::5]), (5, updates)):
        estimates = refreshed(initial, force, layout, models, z, selected, hz)
        predictions.update({f'{method}_{hz}hz': p for method, p in estimates.items()})

    with np.load(recording, allow_pickle=False) as data:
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
                source_sha256=sha, camera_sha256=camera_sha,
                post_worlds=len(first[0]), repeat_worlds=len(repeated[0]),
                accepted=int(valid.sum()), scheduled=int(valid.size),
                accepted_1hz=int(valid[:, 4::5].sum()), scheduled_1hz=int(valid[:, 4::5].size),
                observed=int(observed.sum()), total=int(observed.size),
                xyz_mm=xyz_mm, angle_deg=angle_deg, within_3mm_5deg=accurate,
                scan=_scan_errors(layout, reference), methods=methods)
