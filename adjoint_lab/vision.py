"""V29 feedback with motion-gated RGB-D velocity and spin updates."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from constrained_lab.vision import _clearance
from coupled_lab.vision import correct_spin
from object_lab.model import CENTER, WIDTH, free_sensor, identify
from object_lab.observations import digest, observe, schedule
from pose_lab.geometry import HZ
from pose_lab.push import orient
from pose_lab.representation import STRIDE
from pose_lab.score import distance, metrics, window
from recursive_lab.pack import WEIGHTS, load_weights
from unified_lab.arm_score import _scan_errors
from unified_lab.shapes import catalog, offsets


V27 = WEIGHTS.parents[2]/'coupled/model/weights.npz'


def impulse_gate(samples, updates, spin, layout, force, z):
    """Causal endpoint twist from a (-3,-1,0) RGB-D burst at each 5 Hz anchor.

    Subtract the expected change in velocity from gravity and known central
    commands before testing for an impulse. Require concurrent linear and
    angular evidence, with a wide rejection band for isolated tracking spikes.
    The thresholds use the earlier val5 camera motion scales. They are fixed
    heuristics, not probabilities. A rejected correction retains the raw twist.
    """
    b, length, n = updates.shape[:3]
    if (samples.shape != (b, length*3, n, 7) or updates.shape != (b, length, n, 13)
            or spin.shape != updates.shape or z.shape != (b, n, 8) or n != len(layout)
            or force.shape != (b, (length+1)*(HZ//5), n, 3)):
        raise ValueError('Inconsistent 5 Hz burst, command or property dimensions')
    valid = np.isfinite(updates).all((2, 3))
    output = updates.copy()
    applied = np.zeros(updates.shape[:3], bool)
    if not valid.any():
        return output, applied
    world, burst = np.nonzero(valid)
    anchor = (burst+1)*(HZ//5)
    first, middle, last = np.moveaxis(samples.reshape(b, length, 3, n, 7)[valid], 1, 0)
    state = updates[valid]

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    def attitude(x):
        return Rotation.from_quat(x[..., 3:7].reshape(-1, 4))

    v, omega = state[..., 7:10], state[..., 10:13]
    last_v = (last[..., :3]-middle[..., :3])*HZ
    last_w = (attitude(last)*attitude(middle).inv()).as_rotvec().reshape(v.shape)*HZ
    # Under semi-implicit integration, v(t) minus the average velocity of
    # the last three ticks equals (a(t-2) + 2 a(t-1)) / (3 Hz).
    mass = CENTER[0]+WIDTH[0]*np.clip(z[world, :, 0], -1., 1.)
    drive = force[world, anchor-2]+2.*force[world, anchor-1]
    expected = drive/(3.*HZ*mass[..., None])
    clearance = _clearance(last[..., :3], orient(last), layout)
    airborne = clearance > .002
    expected[..., 2] -= airborne*(9.81/HZ)
    residual = norm(last_v-v-expected)
    turn = norm(last_w-omega)
    tracked = np.isfinite(first).all(-1)
    plausible = (norm(last_w) < 65.) & (norm(last_v) < 3.5) & (residual < 1.2)
    impulse = (tracked & plausible & (residual > .03) & (turn > .65)
               & (turn < 6.+140.*residual))
    # The shortest time difference is noisy. Saturate the linear correction
    # at 0.45 m/s and use V28's regularized endpoint spin during a strike.
    change = last_v-v
    confidence = residual**2/(residual**2+.035**2)
    limit = np.minimum(1., .45/np.maximum(norm(change), 1.e-9))
    dv = np.where(impulse[..., None], change*(limit*confidence)[..., None], 0.)
    # Correct normal flight lag only if the final difference confirms the
    # free-motion prior. This update does not modify the spin.
    flying = tracked & plausible & airborne & (residual < .025) & (norm(expected) < .3)
    dv[flying] = expected[flying]
    output[..., 7:10][valid] = v+dv
    output[..., 10:13][valid] = np.where(impulse[..., None], spin[valid][..., 10:13], omega)
    applied[valid] = impulse
    return output, applied


def refreshed(initial, force, layout, w, old, z, updates, spin, corrected, hz):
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
            or corrected.shape != updates.shape or spin.shape != updates.shape):
        raise ValueError('Inconsistent capture, burst state or feature dimensions')
    valid = np.isfinite(updates).all((2, 3))
    for candidate in (spin, corrected):
        if (not np.array_equal(valid, np.isfinite(candidate).all((2, 3)))
                or not np.array_equal(updates[..., :7], candidate[..., :7], equal_nan=True)):
            raise ValueError('Changing twist cannot change burst acceptance or pose')
    groups = {}
    for i in range(b):
        edges = np.r_[0, (np.flatnonzero(valid[i])+1)*period, steps]
        for start, stop in zip(edges[:-1], edges[1:]):
            groups.setdefault(stop-start, []).append((i, start))
    result = {k: np.empty((b, steps//STRIDE, count, 7))
              for k in ('v27_raw', 'v28_feedback', 'raw', 'spin', 'feedback', 'hold')}
    for span, cases in groups.items():
        i, start = np.array(cases).T
        state = initial[i].astype(float)
        refresh = start > 0
        take = np.s_[i[refresh], start[refresh]//period-1]
        state[refresh] = updates[take]
        rotated, adjusted = state.copy(), state.copy()
        rotated[refresh], adjusted[refresh] = spin[take], corrected[take]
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
        result['v27_raw'][target] = previous
        result['v28_feedback'][target] = changed(old, previous, rotated)
        result['raw'][target] = direct
        result['spin'][target] = changed(w, direct, rotated)
        result['feedback'][target] = changed(w, direct, adjusted)
    return result


def trajectories(root, key='a29five'):
    """Return method arrays [world, time, object, XYZ+XYZW] excluding t=0.

    The initial state is separate. valid[i, j] controls only times strictly
    after (j+1)/5 seconds in world i. samples are the per-pixel pose fits.

    All models get the prescribed initial state and force schedule. The same
    object-identification features are retained across measurement updates.
    Recorded motion, shape IDs and contacts are opened for scoring only.
    """
    import torch
    from coupled_lab.model import forecast

    torch.set_num_threads(1)
    root = Path(root)
    src = root/'data'
    checkpoint = root/'model/weights.npz'
    w, old = load_weights(checkpoint), load_weights(V27)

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
    predictions = {'v27_open': forecast(initial, force, layout, old, z, mode='adaptive'),
                   'open': forecast(initial, force, layout, w, z, mode='adaptive')}
    valid = np.isfinite(updates).all((2, 3))
    spin = correct_spin(samples, updates, layout)
    corrected, applied = impulse_gate(samples, updates, spin, layout, force, z)
    delta = np.linalg.norm(corrected[..., 10:13]-updates[..., 10:13], axis=-1)
    dv = np.linalg.norm(corrected[..., 7:10]-updates[..., 7:10], axis=-1)
    stats = {}
    for hz, sl in ((1, slice(4, None, 5)), (5, slice(None))):
        name = f'{hz}hz'
        methods = refreshed(initial, force, layout, w, old, z, updates[:, sl], spin[:, sl],
                            corrected[:, sl], hz)
        predictions.update({f'{method}_{name}': p for method, p in methods.items()})
        change = delta[:, sl][valid[:, sl]]
        speed = dv[:, sl][valid[:, sl]]
        stats[name] = dict(body_updates=int(change.size), adjusted=int((change > 1.e-8).sum()),
                           impulses=int(applied[:, sl].sum()), velocity_updates=int((speed > 1.e-8).sum()),
                           mean_change_m_s=float(speed.mean()) if speed.size else None,
                           mean_change_rad_s=float(change.mean()) if change.size else None)

    return dict(predictions=predictions, initial=initial, layout=layout, valid=valid,
                ticks=ticks, samples=samples, steps=steps, sha=sha, camera_sha=camera_sha,
                model_sha256=digest(checkpoint), spin=stats, change=delta, dv=dv, applied=applied)


def evaluate(root, key='a29five', *, return_replay=False):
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
                  model_sha256=replay['model_sha256'], baseline_sha256=digest(V27),
                  encoder_sha256=digest(WEIGHTS), spin=replay['spin'],
                  post_worlds=len(first[0]), repeat_worlds=len(repeated[0]),
                  accepted=int(valid.sum()), scheduled=int(valid.size),
                  accepted_1hz=int(valid[:, 4::5].sum()), scheduled_1hz=int(valid[:, 4::5].size),
                  observed=int(observed.sum()), total=int(observed.size),
                  xyz_mm=xyz_mm, angle_deg=angle_deg, within_3mm_5deg=accurate,
                  scan=_scan_errors(layout, reference), methods=methods)
    return (scores, replay) if return_replay else scores
