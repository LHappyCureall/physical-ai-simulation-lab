"""V26 online RGB-D fusion. Only old, accepted bursts set the two gains."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from object_lab.model import free_sensor, identify
from object_lab.observations import digest, observe, schedule
from pose_lab.geometry import HZ
from pose_lab.representation import STRIDE
from pose_lab.score import distance, metrics, project, window
from recursive_lab import vision as legacy
from recursive_lab.pack import WEIGHTS, load_weights
from unified_lab.arm_score import _scan_errors
from unified_lab.shapes import catalog, offsets


V23 = WEIGHTS.parents[2]/'recursive/model/weights.npz'
NOISE = np.array([1., 1.])  # mm, degrees
RATE = .25


def blend(a, b, gain, layout):
    """Interpolate centroids and shortest SO(3) arcs at separate gains."""
    result = a.astype(float, copy=True)
    result[..., :3] += gain[..., :1]*(b[..., :3]-a[..., :3])
    q = Rotation.from_quat(a[..., 3:7].reshape(-1, 4))
    delta = Rotation.from_quat(b[..., 3:7].reshape(-1, 4))*q.inv()
    rotation = Rotation.from_rotvec(delta.as_rotvec()*gain[..., 1:].reshape(-1, 1))*q
    result[..., 3:] = rotation.as_quat().reshape(a.shape[:-1]+(4,))
    return project(result, layout)


def gains(previous, adaptive, updates, available, period):
    """Estimate relative predictive variances per world, body and modality.

    Limit the influence of a bad burst by normalizing each pair of squared
    innovations by its own sum, including a sensor noise floor. Starting with
    equal trust, update an exponential average of the relative variances.
    The old solver's share of variance is the adaptive solver's inverse-
    variance weight. These are heuristic gains for correlated predictors.
    """
    b, length, n = previous.shape[:3]
    gain = np.zeros((b, length, n, 2))
    share = np.full((b, n, 2), .5)
    events = 0
    for start in range(0, length, period):
        stop = start+period
        gain[:, start:stop] = share[:, None]
        if stop == length:
            break
        sample = updates[:, stop//period-1]
        ok = available[:, stop-1] & np.isfinite(sample).all((1, 2))
        if not ok.any():
            continue
        events += int(ok.sum())

        def variance(p):
            return np.stack(distance(p[ok, stop-1], sample[ok]), axis=-1)**2+NOISE**2

        left, right = variance(previous), variance(adaptive)
        share[ok] += RATE*(left/(left+right)-share[ok])
    gain[~available] = 0.
    return gain, events


def refreshed(initial, force, layout, w, old, z, updates, hz):
    """Restart at the same observed twists and poses for every method.

    V24 continues through missing bursts. V25 has a one-second budget per
    accepted start. A longer gap uses V23 raw for raw and V24 for corrected
    methods until a new measurement arrives. No frames are dropped.
    """
    from .model import forecast

    base = legacy.refreshed(initial, force, layout, old, z, updates, hz)
    raw, corrected = base['raw'].copy(), base['feedback'].copy()
    available = np.zeros(raw.shape[:2], bool)
    period, steps = HZ//hz, force.shape[1]
    groups = {}
    for i in range(len(initial)):
        valid = np.flatnonzero(np.isfinite(updates[i]).all((1, 2)))
        edges = np.r_[0, (valid+1)*period, steps]
        for start, end in zip(edges[:-1], edges[1:]):
            span = min(end-start, HZ)
            state = initial[i] if start == 0 else updates[i, start//period-1]
            groups.setdefault(span, []).append((i, start, state))
    for span, cases in groups.items():
        state = np.stack([s for _, _, s in cases])
        commands = np.stack([force[i, j:j+span] for i, j, _ in cases])
        context = np.stack([z[i] for i, _, _ in cases])
        poses = forecast(state, commands, layout, w, context, mode='adaptive')
        adjusted = legacy.feedback(state, poses, commands, layout, context)
        for k, (i, j, _) in enumerate(cases):
            target = np.s_[i, j//STRIDE:(j+span)//STRIDE]
            raw[target], corrected[target] = poses[k], adjusted[k]
            available[target] = True

    previous = base['feedback']
    gain, events = gains(previous, corrected, updates, available, period//STRIDE)
    fixed = np.full_like(gain, .5)
    fixed[~available] = 0.
    predictions = dict(v24_feedback=previous, hold=base['hold'], raw=raw, corrected=corrected,
                       equal=blend(previous, corrected, fixed, layout),
                       feedback=blend(previous, corrected, gain, layout))
    mean = gain[available].mean((0, 1))
    summary = dict(paired_updates=events, fallback_frames=int((~available).sum()),
                   world_frames=int(available.size), mean_adaptive_xyz_weight=float(mean[0]),
                   mean_adaptive_angle_weight=float(mean[1]))
    return predictions, gain, summary


def trajectories(root, key='i25five'):
    """Return method arrays [world, time, object, XYZ+XYZW] excluding t=0.

    The initial state is separate. valid[i, j] controls only times strictly
    after (j+1)/5 seconds in world i. samples are the per-pixel pose fits.

    All models get the prescribed initial state and force schedule. The same
    object-identification features are retained across measurement updates.
    Recorded motion, shape IDs and contacts are opened for scoring only.
    """
    import torch
    from .model import forecast

    torch.set_num_threads(1)
    root = Path(root)
    src = root/'data'
    checkpoint = root/'model/weights.npz'
    w, old = load_weights(checkpoint), load_weights(V23)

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
    predictions = {'open': forecast(initial, force, layout, w, z, mode='adaptive')}
    valid = np.isfinite(updates).all((2, 3))
    weights, fusion = {}, {}
    for hz, selected in ((1, updates[:, 4::5]), (5, updates)):
        name = f'{hz}hz'
        methods, weights[name], fusion[name] = refreshed(initial, force, layout, w, old, z, selected, hz)
        predictions.update({f'{method}_{name}': p for method, p in methods.items()})

    return dict(predictions=predictions, initial=initial, layout=layout, valid=valid,
                ticks=ticks, samples=samples, steps=steps, sha=sha, camera_sha=camera_sha,
                model_sha256=digest(checkpoint), weights=weights, fusion=fusion)


def evaluate(root, key='i25five'):
    """Compare all forecasts on the same frames, contacts and visual updates."""
    src = Path(root)/'data'
    replay = trajectories(root, key)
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
                model_sha256=replay['model_sha256'], baseline_sha256=digest(V23),
                encoder_sha256=digest(WEIGHTS), fusion=replay['fusion'],
                post_worlds=len(first[0]), repeat_worlds=len(repeated[0]),
                accepted=int(valid.sum()), scheduled=int(valid.size),
                accepted_1hz=int(valid[:, 4::5].sum()), scheduled_1hz=int(valid[:, 4::5].size),
                observed=int(observed.sum()), total=int(observed.size),
                xyz_mm=xyz_mm, angle_deg=angle_deg, within_3mm_5deg=accurate,
                scan=_scan_errors(layout, reference), methods=methods)
