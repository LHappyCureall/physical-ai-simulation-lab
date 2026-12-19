"""Independent one-second paddle forecasts for the V34 three-body test."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from object_lab.check import validate
from object_lab.diagnostics import paired
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read
from pose_lab.score import distance
from shooting_lab.paddle import _calibration, _inputs, _stroke
from spatial_lab.model import load

from .robot import V22_WEIGHTS, V32_WEIGHTS


KEY = 'arm34test'
METHODS = ('v31', 'v33', 'reduced', 'native')
METRICS = ('target_mm', 'target_deg', 'neighbor_mm', 'joint_mm', 'joint_rotation_deg')


def _pose(planar, start):
    """Match V32 shooting's planar convention with the initial height held fixed."""
    if planar.shape != start.shape[:-1]+(3,):
        raise ValueError('Expected one planar pose per initial body')
    result = np.zeros((*planar.shape[:-1], 7))
    result[..., :2] = planar[..., :2]
    result[..., 2] = start[..., 2]
    result[..., 5] = np.sin(planar[..., 2]/2.)
    result[..., 6] = np.cos(planar[..., 2]/2.)
    return result


def _native(verifier, s, cmd, layout, points):
    """One queue, one nominal material hypothesis and one stroke per world."""
    if (s.shape != (len(s), 3, 13) or np.any(s[..., 7:] != 0.)
            or cmd.shape != (len(s), 5) or points.shape != (len(s), 5, 3, 8)):
        raise ValueError('The native verifier requires stationary initial objects')
    result, solvers = [], []
    for initial, stroke, group in zip(s, cmd, points):
        raw, solver = verifier.predict(initial[:, :7].copy(), stroke[None, None].copy(),
                                       layout, group[:1].copy(), adaptive=True)
        if raw.shape != (1, 1, 1, 3, 7) or not isinstance(solver, dict):
            raise ValueError('Expected one native endpoint and solver log per world')
        result.append(raw[0, 0, 0].copy())
        solvers.append(solver)
    return np.stack(result), solvers


def _solver(rows):
    """Validate all 60-tick verifier passes before reducing diagnostic counts."""
    counts = ('ticks', 'newton', 'pcg', 'blocks', 'diagonal', 'fallback', 'unconverged')
    for row in rows:
        if (set(row) != {*counts, 'peak_residual'}
                or any(type(row[k]) is not int or row[k] < 0 for k in counts)
                or row['ticks'] != 60 or row['newton'] != row['blocks']+row['diagonal']
                or max(row['fallback'], row['unconverged']) > 60
                or not np.isfinite(row['peak_residual']) or row['peak_residual'] < 0.):
            raise ValueError('Incomplete native solver diagnostics')
    return dict(worlds=len(rows), peak_residual=max(r['peak_residual'] for r in rows),
                **{k: sum(r[k] for r in rows) for k in counts})


def _forecast(src, paths, workers):
    """No main stroke endpoints, contact labels or physical parameters as inputs."""
    from coupled_lab.paddle import predict
    from .native import Verifier

    with np.load(src/f'{KEY}.npz', allow_pickle=False) as data:
        s, cmd, layout, points = _inputs(data, load(V22_WEIGHTS))
    estimates = {name: predict(s, cmd, layout, points[:, 0], load(paths[name]))
                 for name in ('v31', 'v33')}
    with np.load(paths['reduced'], allow_pickle=False) as weights:
        p, radius, fixed = _stroke(s, cmd, layout, points, weights)
    estimates['reduced'] = _pose(p, s)
    verifier = Verifier(paths['native'], workers=workers)
    try:
        estimates['native'], info = _native(verifier, s, cmd, layout, points)
    finally:
        verifier.close()
    return estimates, (radius, fixed), _solver(info)


def _yaw(p):
    matrix = Rotation.from_quat(p[..., 3:7].reshape(-1, 4)).as_matrix()
    return np.arctan2(matrix[:, 1, 0], matrix[:, 0, 0]).reshape(p.shape[:-1])


def _errors(prediction, truth):
    """Separate yaw and SO(3) and give each body equal weight in joint metrics."""
    if prediction.shape != truth.shape or truth.shape[1:] != (3, 7):
        raise ValueError('Expected matching batches of three rigid transforms')
    for pose in (truth, prediction):
        if (not np.isfinite(pose).all()
                or not np.allclose(np.linalg.norm(pose[..., 3:], axis=-1), 1., atol=2.e-5)):
            raise ValueError('Expected finite poses with unit quaternions')
    delta = _yaw(prediction)-_yaw(truth)
    yaw = np.rad2deg(np.abs(np.arctan2(np.sin(delta), np.cos(delta))))
    xy = np.linalg.norm(prediction[..., :2]-truth[..., :2], axis=-1)*1000.
    xyz, rotation = distance(prediction, truth)
    errors = {}
    for suffix, value in (('mm', xy), ('deg', yaw), ('xyz_mm', xyz), ('rotation_deg', rotation)):
        errors['target_'+suffix] = value[:, 0]
        errors['neighbor_'+suffix] = value[:, 1:].mean(axis=1)
        errors['joint_'+suffix] = value.mean(axis=1)
    return errors


def _compare(predictions, truth, hit):
    if hit.shape != (len(truth),) or hit.dtype.kind != 'b' or not hit.any():
        raise ValueError('Expected a nonempty contact subset')
    methods, comparisons = {}, {}
    errors = {k: _errors(predictions[k], truth) for k in METHODS}
    for name, values in errors.items():
        row = {key: float(v.mean()) for key, v in values.items()}
        row.update({'contact_'+key: float(v[hit].mean()) for key, v in values.items()})
        row['per_world'] = {key: v.tolist() for key, v in values.items()}
        methods[name] = row
    for left, right in combinations(METHODS, 2):
        a, b = errors[left], errors[right]
        delta = {key: paired(a[key], b[key]) for key in a}
        delta.update({'contact_'+key: paired(a[key][hit], b[key][hit]) for key in a})
        comparisons[left+'_vs_'+right] = delta
    return methods, comparisons


def _agreement(torch_pose, native_pose):
    """Two independent predictions of the same action, without simulator labels."""
    xyz, rotation = distance(torch_pose, native_pose)
    return dict(mean_xyz_mm=float(xyz.mean()), max_xyz_mm=float(xyz.max()),
                mean_rotation_deg=float(rotation.mean()), max_rotation_deg=float(rotation.max()),
                p95_xyz_mm=float(np.percentile(xyz, 95)), p95_rotation_deg=float(np.percentile(rotation, 95)),
                worlds=len(xyz), objects=int(xyz.size),
                protocol='V33 native uses a tighter solver tolerance than V33 Torch. Differences '
                         'measure endpoint agreement across implementations and tolerances.')


def evaluate(root, *, workers=6):
    """Verify data and frozen priors, make predictions, then score the endpoints."""
    import torch
    from shooting_lab.fit import audit
    from .train import BASE, BASE_SHA

    torch.set_num_threads(1)
    root = Path(root)
    src = root/'data'
    capture = validate(src, KEY)
    paths = dict(v31=BASE, v33=root/'model/weights.npz', reduced=V32_WEIGHTS)
    paths['native'] = paths['v33']
    hashes = {k: digest(path) for k, path in paths.items()}
    encoder = digest(V22_WEIGHTS)
    if hashes['v31'] != BASE_SHA:
        raise ValueError('Changed V31 checkpoint')
    audit(V32_WEIGHTS.parent)
    record = read(V32_WEIGHTS.parent/'train.json')
    if not record['executed']:
        raise ValueError('Expected the adapted V32 push model')
    predictions, interval, solver = _forecast(src, paths, workers)
    if (hashes != {k: digest(path) for k, path in paths.items()}
            or encoder != digest(V22_WEIGHTS) or digest(src/f'{KEY}.npz') != capture['sha256']):
        raise ValueError('Archive or model changed during evaluation')
    with np.load(src/f'{KEY}.npz', allow_pickle=False) as data:
        truth = data['state'][:, -1, :, :7].astype(float)
        hit = (data['pair'] > .001).any((1, 2, 3))
    methods, comparisons = _compare(predictions, truth, hit)
    errors = methods['reduced']['per_world']['target_mm']
    calibration = _calibration(np.asarray(errors), *interval, hit)
    meta = record['calibration']
    calibration.update(q90=float(meta['q90']), calibration_strokes=int(meta['count']))
    methods['reduced']['calibration'] = calibration
    return dict(capture=capture, methods=methods, paired=comparisons,
                contact_worlds=int(hit.sum()), contact_ids=np.flatnonzero(hit).tolist(),
                weights_sha256=hashes, encoder_sha256=encoder, material_points=5,
                native_solver=solver, native_vs_torch=_agreement(predictions['v33'], predictions['native']),
                inputs='Stationary initial poses, stroke command, geometry and a separate probe. '
                       'Each prediction uses the central point from the same material posterior. '
                       'Only the V32 radius uses all five points.',
                endpoint='At 1 s. The mm and deg fields report XY distance and absolute wrapped yaw. '
                         'The xyz_mm and rotation_deg fields use 3D distance and SO(3) geodesic. '
                         'Target is body zero. Neighbor averages both other objects. Joint averages '
                         'all three equally. V32 holds initial height with zero pitch and roll.',
                contact='Any main stroke object pair impulse above 0.001 N s.',
                calibration='The V32 target XY radius and fixed bound use earlier V30 decisions. '
                            'Coverage on this different domain is empirical.',
                bootstrap='Paired worlds, left minus right. Positive favors right. '
                          '10000 draws, seed 18117, 95% percentile intervals.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    result = evaluate(args.root, workers=args.workers)
    save(args.root/'scores/paddle.json', result)
    for name, row in result['methods'].items():
        print(name, *(round(row[k], 4) for k in METRICS))
    print('Native vs Torch', result['native_vs_torch'])
