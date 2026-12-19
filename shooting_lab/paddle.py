"""Independent one-second endpoint comparison for the V32 paddle benchmark."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np

from constrained_lab.planner import update
from coupled_lab.planner import PROB, _points
from object_lab.check import validate
from object_lab.diagnostics import paired
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read
from spatial_lab.model import load
from unified_lab.shapes import catalog, offsets
from .robot import V22_WEIGHTS, V29_WEIGHTS


KEY = 'arm32test'
METHODS = ('v29', 'full', 'sim', 'push')
METRICS = ('target_mm', 'target_deg', 'neighbor_mm')


def _inputs(data, encoder):
    """Inputs available before the evaluated stroke. No fitted case labels."""
    ids = data['ids']
    s, cmd = data['state0'], data['cmd']
    pre = data['probe_state']
    probe = data['probe_cmd']
    impulse = data['probe_push'].sum((1, 2))
    if (ids.shape != (len(s), 3) or not np.all(ids == ids[0]) or len(PROB) != 5
            or s.shape != (len(s), 3, 13) or cmd.shape != (len(s), 5)
            or pre.shape != (len(s), 121, 3, 13) or probe.shape != cmd.shape
            or impulse.shape != (len(s),)):
        raise ValueError('Inconsistent paddle protocol')
    layout = tuple(offsets(catalog()[i]) for i in ids[0])
    points = []
    for initial, action, endpoint, total in zip(pre[:, 0, :, :7], probe, pre[:, -1, :, :7], impulse):
        history = [(initial, action, endpoint, float(total))]
        z, posterior = update(history, layout, encoder)
        points.append(_points(z, posterior))
    points = np.stack(points)
    if points.shape != (len(s), 5, 3, 8) or not np.isfinite(points).all():
        raise ValueError('Invalid probe posterior')
    return s, cmd, layout, points


def _stroke(s, command, layout, points, weights):
    """Report the central prediction and use all five scenarios for scale."""
    import torch
    from .surrogate import network, pack_layout, planar, radius_features

    start = planar(s)
    cells = np.broadcast_to(pack_layout(layout), (len(s), 3, 7, 2))
    z = points[:, :, 0, :2]
    materials = torch.as_tensor(z.reshape(-1, 2), dtype=torch.float32)
    inputs = [torch.tensor(np.repeat(x, len(PROB), axis=0), dtype=torch.float32)
              for x in (start, command, cells)]
    with torch.no_grad():
        result = network(weights)(*inputs, materials).reshape(len(s), len(PROB), 3, 3).numpy()
    q, fixed = float(weights['_q90']), float(weights['_constant_mm'])
    radii = q*radius_features(result, start)
    if (not np.isfinite(result).all() or not np.isfinite(radii).all() or np.any(radii <= 0)
            or not np.isfinite(fixed) or fixed <= 0):
        raise ValueError('Invalid surrogate forecast or calibration')
    return result[:, 0], radii, fixed


def _forecast(src, paths):
    from coupled_lab.paddle import predict
    from .surrogate import planar

    with np.load(src/f'{KEY}.npz', allow_pickle=False) as data:
        s, cmd, layout, points = _inputs(data, load(V22_WEIGHTS))
    estimates, intervals = {}, {}
    for method in ('v29', 'full'):
        p = predict(s, cmd, layout, points[:, 0], load(paths[method]))
        estimates[method] = planar(p)
    for method in ('sim', 'push'):
        with np.load(paths[method], allow_pickle=False) as weights:
            pred, radius, fixed = _stroke(s, cmd, layout, points, weights)
        estimates[method] = pred
        intervals[method] = radius, fixed
    return estimates, intervals


def _errors(prediction, truth):
    if (prediction.shape != truth.shape or truth.shape[1:] != (3, 3)
            or not np.isfinite(prediction).all() or not np.isfinite(truth).all()):
        raise ValueError('Invalid planar poses')
    delta = prediction.astype(float)-truth
    xy = 1000.*np.linalg.norm(delta[..., :2], axis=-1)
    yaw = np.rad2deg(abs(np.arctan2(np.sin(delta[:, 0, 2]), np.cos(delta[:, 0, 2]))))
    return dict(target_mm=xy[:, 0], target_deg=yaw, neighbor_mm=xy[:, 1:].mean(1))


def _calibration(error, radius, fixed, hit):
    if error.shape != radius.shape or hit.shape != error.shape:
        raise ValueError('Inconsistent radius, contact or target dimensions')

    def group(take):
        e, r = error[take], radius[take]
        return dict(worlds=len(e), coverage=float(np.mean(e <= r)), mean_upper_mm=float(r.mean()),
                    constant_coverage=float(np.mean(e <= fixed)), constant_mm=float(fixed))

    return dict(nominal=.90, radius_mm=radius.tolist(), **group(slice(None)), contact=group(hit))


def _compare(predictions, intervals, truth, hit):
    if hit.shape != (len(truth),) or hit.dtype.kind != 'b' or not hit.any():
        raise ValueError('Expected a nonempty contact subset')
    methods, comparisons, errors = {}, {}, {}
    for name in METHODS:
        errors[name] = values = _errors(predictions[name], truth)
        methods[name] = row = {key: float(v.mean()) for key, v in values.items()}
        row.update({'contact_'+key: float(v[hit].mean()) for key, v in values.items()})
        row['per_world'] = {key: v.tolist() for key, v in values.items()}
        if name in intervals:
            row['calibration'] = _calibration(values['target_mm'], *intervals[name], hit)
    for left, right in combinations(METHODS, 2):
        a, b = errors[left], errors[right]
        diff = {k: paired(a[k], b[k]) for k in METRICS}
        diff.update({'contact_'+k: paired(a[k][hit], b[k][hit]) for k in METRICS})
        comparisons[left+'_vs_'+right] = diff
    return methods, comparisons


def evaluate(root):
    """Verify input archives, forecast with the probe, then score all worlds."""
    import torch
    from .fit import audit
    from .surrogate import planar

    torch.set_num_threads(1)
    root = Path(root)
    src = root/'data'
    capture = validate(src, KEY)
    paths = {'v29': V29_WEIGHTS, 'full': root/'model/weights.npz',
             'sim': root/'sim/weights.npz', 'push': root/'push/weights.npz'}
    meta = {}
    for name in ('sim', 'push'):
        path = paths[name].parent
        audit(path)
        training = read(path/'train.json')
        if bool(training['executed']) != (name == 'push'):
            raise ValueError('Mismatched surrogate training set')
        meta[name] = training['calibration']
    estimates, intervals = _forecast(src, paths)
    with np.load(src/f'{KEY}.npz', allow_pickle=False) as data:
        truth = planar(data['state'][:, -1, :, :7])
        hit = (data['pair'] > .001).any((1, 2, 3))
    methods, comparisons = _compare(estimates, intervals, truth, hit)
    for name in meta:
        methods[name]['calibration'].update(q90=float(meta[name]['q90']),
                                            calibration_strokes=int(meta[name]['count']))
    return dict(capture=capture, methods=methods, paired=comparisons,
                contact_worlds=int(hit.sum()), contact_ids=np.flatnonzero(hit).tolist(),
                weights_sha256={name: digest(path) for name, path in paths.items()},
                encoder_sha256=digest(V22_WEIGHTS), material_points=5,
                inputs='Known initial pose and twist, command, geometry and one separate probe. '
                       'All methods use the same central estimate from the V21 material grid.',
                endpoint='At 1 s. Target XY in mm, absolute wrapped target yaw in degrees, '
                         'mean XY error across both neighbors in mm.',
                contact='Any recorded object pair above 0.001 N s during the evaluated stroke.',
                calibration='Target XY radius from five material scenarios. Fixed and scaled '
                            '90% thresholds come from earlier V30 robot decisions. This paddle '
                            'domain differs from those decisions, so coverage is empirical.',
                bootstrap='Left minus right over paired worlds. Positive favors right. '
                          '10000 draws, seed 18117, 95% percentile intervals.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    result = evaluate(root)
    save(root/'scores'/f'{KEY}.json', result)
    for name, row in result['methods'].items():
        print(name, *(round(row[k], 3) for k in METRICS))
