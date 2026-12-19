"""V28 camera feedback. Estimate the latest spin before restarting V27."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from constrained_lab.vision import _clearance
from object_lab.model import free_sensor, identify
from object_lab.observations import digest, observe, schedule
from pose_lab.geometry import HZ
from pose_lab.push import orient
from pose_lab.representation import STRIDE
from pose_lab.score import distance, metrics, window
from recursive_lab.pack import WEIGHTS, load_weights
from unified_lab.arm_score import _scan_errors
from unified_lab.shapes import catalog, offsets


V25 = WEIGHTS.parents[2]/'implicit/model/weights.npz'


def correct_spin(samples, updates, layout):
    """Estimate endpoint angular velocity from each causal RGB-D triplet.

    The ordinary restart uses the t-3 to t rotation when possible. Its low
    noise comes with a lag during impacts. Favor t-1 to t when either the
    translational velocity or the spin changed appreciably. Damp small
    jitter on flat supports and retain the previous fit for implausible
    one-tick jumps. Thresholds are heuristics from the earlier val5 capture.
    """
    b, length, n = updates.shape[:3]
    if (updates.shape != (b, length, n, 13) or samples.shape != (b, length*3, n, 7)
            or n != len(layout)):
        raise ValueError('Expected three RGB-D poses per restart and body')
    result = updates.copy()
    valid = np.isfinite(updates).all((2, 3))
    if not valid.any():
        return result
    _, middle, last = np.moveaxis(samples.reshape(b, length, 3, n, 7)[valid], 1, 0)
    state = updates[valid]

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    def rotation(p):
        return Rotation.from_quat(p[..., 3:7].reshape(-1, 4))

    old = state[..., 10:13]
    recent = (rotation(last)*rotation(middle).inv()).as_rotvec().reshape(old.shape)*HZ
    velocity = (last[..., :3]-middle[..., :3])*HZ
    change = norm(recent-old)
    impulse = norm(velocity-state[..., 7:10])
    evidence = (change/.65)**2+(impulse/.045)**2
    weight = evidence/(1.+evidence)
    # A single pose quantization error is magnified 120 times in the
    # one-tick difference. Cap the rate and reject unsupported large jumps.
    weight[(norm(recent) > 75.) | ((change > 12.) & (impulse < .025))] = 0.
    spin = old+weight[..., None]*(recent-old)
    R = orient(state)
    supported = (_clearance(state[..., :3], R, layout) < .002)
    level = abs(R[..., 2, :]).max(-1) > .9998
    quiet = (supported & level & (norm(velocity) < .03)
             & (norm(state[..., 7:10]) < .03) & (norm(spin) < .4))
    spin[quiet] = 0.
    result[..., 10:13][valid] = spin
    return result


def refreshed(initial, force, layout, w, old, z, updates, corrected, hz):
    """Predict through each boundary before accepting the next start.

    Missing camera states extend the previous forecast without truncation.
    Identical segment lengths are batched, separately for the two solvers.
    """
    from implicit_lab.model import forecast as baseline
    from .model import forecast

    b, steps, count = force.shape[:3]
    if hz not in (1, 5):
        raise ValueError('Expected 1 or 5 Hz visual updates')
    period = HZ//hz
    if (steps % period or period % STRIDE or initial.shape != (b, count, 13)
            or updates.shape != (b, steps//period-1, count, 13)
            or z.shape != (b, count, 8) or len(layout) != count
            or corrected.shape != updates.shape or not np.array_equal(
                corrected[..., :10], updates[..., :10], equal_nan=True)):
        raise ValueError('Inconsistent capture, burst state or feature dimensions')
    valid = np.isfinite(updates).all((2, 3))
    if not np.array_equal(valid, np.isfinite(corrected).all((2, 3))):
        raise ValueError('Changing spin cannot change burst acceptance')
    groups = {}
    for i in range(b):
        edges = np.r_[0, (np.flatnonzero(valid[i])+1)*period, steps]
        for start, stop in zip(edges[:-1], edges[1:]):
            groups.setdefault(stop-start, []).append((i, start))
    result = {k: np.empty((b, steps//STRIDE, count, 7))
              for k in ('v25_raw', 'raw', 'feedback', 'hold')}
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
        result['v25_raw'][target] = baseline(state, f, layout, old, z[i], mode='adaptive')
        result['raw'][target] = forecast(state, f, layout, w, z[i], mode='adaptive')
        result['feedback'][target] = forecast(adjusted, f, layout, w, z[i], mode='adaptive')
    return result


def trajectories(root, key='i27five'):
    """Return method arrays [world, time, object, XYZ+XYZW] excluding t=0.

    The initial state is separate. valid[i, j] controls only times strictly
    after (j+1)/5 seconds in world i. samples are the per-pixel pose fits.

    All models get the prescribed initial state and force schedule. The same
    object-identification features are retained across measurement updates.
    Recorded motion, shape IDs and contacts are opened for scoring only.
    """
    import torch
    from implicit_lab.model import forecast as baseline
    from .model import forecast

    torch.set_num_threads(1)
    root = Path(root)
    src = root/'data'
    checkpoint = root/'model/weights.npz'
    w, old = load_weights(checkpoint), load_weights(V25)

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
    predictions = {'v25_open': baseline(initial, force, layout, old, z, mode='adaptive'),
                   'open': forecast(initial, force, layout, w, z, mode='adaptive')}
    valid = np.isfinite(updates).all((2, 3))
    corrected = correct_spin(samples, updates, layout)
    delta = np.linalg.norm(corrected[..., 10:13]-updates[..., 10:13], axis=-1)
    stats = {}
    for hz, sl in ((1, slice(4, None, 5)), (5, slice(None))):
        name = f'{hz}hz'
        methods = refreshed(initial, force, layout, w, old, z, updates[:, sl], corrected[:, sl], hz)
        predictions.update({f'{method}_{name}': p for method, p in methods.items()})
        change = delta[:, sl][valid[:, sl]]
        stats[name] = dict(body_updates=int(change.size), adjusted=int((change > 1.e-8).sum()),
                           mean_change_rad_s=float(change.mean()) if change.size else None)

    return dict(predictions=predictions, initial=initial, layout=layout, valid=valid,
                ticks=ticks, samples=samples, steps=steps, sha=sha, camera_sha=camera_sha,
                model_sha256=digest(checkpoint), spin=stats, change=delta)


def evaluate(root, key='i27five', *, return_replay=False):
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
    scores = dict(split=key, worlds=b, objects=count, seconds=steps/HZ,
                  source_sha256=replay['sha'], camera_sha256=replay['camera_sha'],
                  model_sha256=replay['model_sha256'], baseline_sha256=digest(V25),
                  encoder_sha256=digest(WEIGHTS), spin=replay['spin'],
                  post_worlds=len(first[0]), repeat_worlds=len(repeated[0]),
                  accepted=int(valid.sum()), scheduled=int(valid.size),
                  accepted_1hz=int(valid[:, 4::5].sum()), scheduled_1hz=int(valid[:, 4::5].size),
                  observed=int(observed.sum()), total=int(observed.size),
                  xyz_mm=xyz_mm, angle_deg=angle_deg, within_3mm_5deg=accurate,
                  scan=_scan_errors(layout, reference), methods=methods)
    return (scores, replay) if return_replay else scores
