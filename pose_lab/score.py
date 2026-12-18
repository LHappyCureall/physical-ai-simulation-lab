"""Score V15 rigid transforms, contact windows, visual refresh and paired executions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import HZ, CELLS, CELL, FLOOR, HEIGHT
from .protocol import sample, forces, tabletop, SPLITS
from .push import predict, load, TIMES, orient
from .predict import forecast, refresh, camera_states, STRIDE
from .arm_score import evaluate as score_robot


def archive(root, key, *, experiment=None):
    source = root/f'{key}.npz'
    meta = json.loads((root/'manifest.json').read_text())
    with source.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    if meta['smoke'] or meta['files'][source.name]['sha256'] != digest or meta['physics_hz'] != HZ:
        raise ValueError('Incomplete or altered physics capture')
    initial, paddle = (sample if experiment is None else experiment.sample)(key)
    w, t = (SPLITS if experiment is None else experiment.SPLITS)[key]
    with np.load(source) as data:
        s, f, pair, push = (data[k] for k in ('state', 'force', 'pair', 'push'))
        np.testing.assert_allclose(data['tcp'], paddle, atol=1.e-5)
        np.testing.assert_allclose(data['paddle'], paddle, atol=1.e-6)
    np.testing.assert_allclose(f, (forces if experiment is None else experiment.forces)(key), atol=1.e-6)
    np.testing.assert_allclose(s[:, 0], initial, atol=3.e-6)
    np.testing.assert_allclose(np.linalg.norm(s[..., 3:7], axis=-1), 1., atol=1.e-4)
    if s.shape != (w, t+1, 3, 13) or not np.isfinite(s).all():
        raise ValueError('Invalid rigid poses')
    np.testing.assert_array_equal(pair, pair.swapaxes(-1, -2))
    return s, f, pair, push, digest


def distance(poses, reference):
    """Translation of centroid in mm and sign-invariant quaternion geodesic in degrees."""
    offset = np.linalg.norm(poses[..., :3]-reference[..., :3], axis=-1)*1000
    angle = (Rotation.from_quat(poses[..., 3:7].reshape(-1, 4)) *
             Rotation.from_quat(reference[..., 3:7].reshape(-1, 4)).inv()).magnitude()
    return offset, np.rad2deg(angle.reshape(offset.shape))


def penetration(poses, layout=CELLS):
    """Depth of the lowest compound-box corner below the table."""
    r = orient(poses)
    offsets = np.stack([(r[..., k, 2, :2]@cells.T).min(-1) for k, cells in enumerate(layout)], -1)
    support = abs(r[..., 2, :]) @ np.array([CELL, CELL, HEIGHT])*.5
    depth = np.maximum(FLOOR-poses[..., 2]+support-offsets, 0.)
    return dict(fraction_over_5mm=float((depth > .005).mean()), peak_mm=float(depth.max()*1000))


def project(poses, layout=CELLS):
    """Translate the oriented compound into the arena. Preserve the predicted rotation."""
    r = orient(poses)
    offsets = [r[..., k, :, :2] @ cells.T for k, cells in enumerate(layout)]
    low = np.stack([o.min(-1) for o in offsets], -2)
    high = np.stack([o.max(-1) for o in offsets], -2)
    radius = abs(r) @ np.array([CELL, CELL, HEIGHT])*.5
    out = poses.copy()
    out[..., :3] = np.clip(poses[..., :3], [-.38, -.38, FLOOR]-low+radius,
                           [.38, .38, np.inf]-high-radius)
    return out


def metrics(poses, truth, after, repeated, layout=CELLS):
    result = dict(floor=penetration(poses, layout))
    for key, d in zip(('xyz_mm', 'angle_deg'), distance(poses, truth)):
        curve = d.mean((0, 2))
        w, t = after
        post = d[w[:, None], t[:, None]+np.arange(HZ//STRIDE)]
        w, t = repeated
        second = d[w[:, None], t[:, None]+np.arange(HZ//STRIDE)]
        result[key] = dict(mean=float(d.mean()), final=float(curve[-1]),
                           after=float(post.mean()) if len(post) else None,
                           repeat=float(second.mean()) if len(second) else None,
                           curve=curve.round(6).tolist(), per_world=d.mean((1, 2)).round(6).tolist())
    return result


def window(pair, second=False):
    hitting = (pair > .001).any((2, 3))
    if second:
        # A new scene-level impact requires a full 100 ms with no pair impulse.
        last = np.maximum.accumulate(np.where(hitting, np.arange(hitting.shape[1]), -1), axis=1)
        hitting[:, 1:] &= (last[:, :-1] >= 0) & (np.arange(1, hitting.shape[1])-last[:, :-1] > STRIDE)
        hitting[:, 0] = False
    first = hitting.argmax(1)//STRIDE
    w = np.flatnonzero(hitting.any(1) & (first+HZ//STRIDE <= hitting.shape[1]//STRIDE))
    return w, first[w]


def tumble(root, key, models, out=None, camera=True):
    s, f, pair, _, sha = archive(root, key)
    w, t = window(pair)
    repeated = window(pair, second=True)
    truth = s[:, STRIDE::STRIDE, :, :7]
    pred = dict(hold=np.repeat(s[:, :1, :, :7], len(truth[0]), axis=1),
                direct=forecast(s[:, 0], f, models, direct=True),
                no_force=forecast(s[:, 0], np.zeros_like(f), models),
                forecast=forecast(s[:, 0], f, models),
                reset=refresh(s[:, 0], f, s[:, HZ:-1:HZ], models))
    pred['raw'] = pred['forecast']
    for name in ('forecast', 'no_force', 'reset'):
        pred[name] = project(pred[name])
    score = dict(worlds=len(s), post_worlds=len(w), repeat_worlds=len(repeated[0]),
                 reference_floor=penetration(s),
                 methods={k: metrics(p, truth, (w, t), repeated) for k, p in pred.items()})
    ranking = np.argsort(score['methods']['forecast']['xyz_mm']['per_world'])
    ids = ranking[[0, len(s)//2, -1]]
    score['examples'] = ids.tolist()
    if out is not None and key != 'endurance':
        for i in ids:
            values = dict(truth=s[i, ::STRIDE, :, :7],
                          events=np.r_[False, (pair[i]>.001).reshape(len(truth[i]), -1).any(-1)])
            for name in ('forecast', 'reset'):
                values[name] = np.concatenate((s[i, :1, :, :7], pred[name][i]))
            np.savez_compressed(out/f'{key}-{i:03d}.npz', **values)
    if camera:
        source = root/f'{key}_camera.npz'
        with np.load(source) as z:
            if str(z['source_sha256']) != sha:
                raise ValueError('Wrong camera source')
        ticks, samples, obs = camera_states(source)
        n = len(samples)
        if n != 8:
            raise ValueError('Expected the first eight camera worlds')
        valid = np.isfinite(samples).all(-1)
        error = distance(samples[valid], s[:n, ticks][valid])
        opt = project(refresh(s[:n, 0], f[:n], obs, models))
        if out is not None:
            for i in range(n):
                events = np.r_[False, (pair[i] > .001).reshape(len(truth[i]), -1).any(-1)]
                updates = np.zeros_like(events)
                updates[HZ//STRIDE:-1:HZ//STRIDE] = np.isfinite(obs[i]).all((1, 2))
                values = dict(truth=s[i, ::STRIDE, :, :7], events=events, updates=updates)
                for name, seq in [('forecast', pred['forecast']), ('reset', pred['reset']), ('optical', opt)]:
                    values[name] = np.concatenate((s[i, :1, :, :7], seq[i]))
                np.savez_compressed(out/f'rgbd-{key}-{i:03d}.npz', **values)
        score['camera'] = dict(worlds=n, total=int(valid.size), observed=int(valid.sum()),
            post_worlds=len(window(pair[:n])[0]), repeat_worlds=len(window(pair[:n], True)[0]),
            updates=int(np.isfinite(obs).all((2, 3)).sum()), xyz_mm=float(error[0].mean()),
            angle_deg=float(error[1].mean()),
            methods={k: metrics(p, truth[:n], window(pair[:n]), window(pair[:n], True)) for k, p in
                     [('open', pred['forecast'][:n]), ('optical', opt), ('reset', pred['reset'][:n])]})
    if key == 'endurance' and camera:
        for method in score['camera']['methods'].values():
            for label in ('xyz_mm', 'angle_deg'):
                curve = np.asarray(method[label]['curve'])
                method[label]['six_second_blocks'] = curve.reshape(4, 60).mean(1).tolist()
    print(key, [(k, round(m['xyz_mm']['mean'], 2), round(m['angle_deg']['mean'], 2))
                 for k, m in score['methods'].items()], flush=True)
    return score


def paddle(root, key, model):
    s, _, pair, push, _ = archive(root, key)
    poses, commands = tabletop(key)
    fut = s[:, TIMES, :, :7]
    pred = predict(poses[..., :7], commands, model, final=False)
    other = predict(poses[..., :7], np.roll(commands, 1, axis=0), model, final=False)
    score = dict(worlds=len(s), tool_contact=int((push > .001).any((1, 2)).sum()),
                 object_contact=int((pair > .001).any((1, 2, 3)).sum()), methods={})
    for k, p in [('hold', np.repeat(s[:, :1, :, :7], len(TIMES), axis=1)),
                 ('shuffled', other), ('action', pred)]:
        d, angle = distance(p, fut)
        score['methods'][k] = dict(target_mm=float(d[:, -1, 0].mean()),
                                   target_deg=float(angle[:, -1, 0].mean()),
                                   all_mm=float(d.mean()), all_deg=float(angle.mean()))
    return score


def evaluate(root, data, robot, out=None, endurance=None):
    models = {k: load(root/f'models/{k}/weights.npz') for k in ('spin', 'motion', 'push')}
    examples = out/'examples' if out else None
    if out:
        examples.mkdir(parents=True, exist_ok=False)
    values = {key: tumble(data, key, models, examples) for key in ('test', 'tilt')}
    values['paddle'] = paddle(data, 'armtest', models['push'])
    values['robot'] = score_robot(robot, root/'models/push/weights.npz', 'test')
    if endurance is not None:
        values['endurance'] = tumble(endurance, 'endurance', models, examples)
    if out:
        for key, result in values.items():
            (out/f'{key}.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n',
                                         encoding='utf8', newline='\n')
    return values


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'data', 'robot', 'out'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--endurance', type=Path, help='Supplementary 24-second capture directory')
    args = parser.parse_args()
    evaluate(args.root, args.data, args.robot, args.out, args.endurance)
