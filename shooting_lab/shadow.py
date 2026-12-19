"""V32 offline next-endpoint replay on the Full policy's recorded strokes.

The commands and observed starts are held fixed. This comparison estimates
forecast error under one policy's action distribution. It cannot estimate
which commands another model would choose or how well it would control Franka.
"""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from spatial_lab import arm_score as base
from spatial_lab.model import load
from .paddle import _errors
from .robot import SPLITS, V29_WEIGHTS


METHODS = ('v29', 'no_spin', 'full', 'sim', 'push')
COHORTS = ('low', 'high')
XY_TOL_MM = .1
YAW_TOL_DEG = .1


def _post_probe(plans, observed, actions):
    """Keep every executed post-probe command, including short final queues."""
    n = len(actions)
    if (n > base.BUDGET or actions.shape != (n, 5) or observed.shape != (n+1, 3, 7)
            or len(plans) not in (n, n+1) or not np.isfinite(actions).all()
            or not np.isfinite(observed[:n]).all()):
        raise ValueError('Invalid sequence of executed actions or RGB-D starts')
    if len(plans) > n and plans[-1]['commands']:
        raise ValueError('Unexpected unexecuted decision')
    rows = []
    for k, action in enumerate(actions):
        decision = plans[k]
        np.testing.assert_allclose(action, decision['commands'][0], rtol=0., atol=1.e-7)
        if k == 0:
            if 'coupled' in decision:
                raise ValueError('The first stroke should be a shared probe')
            continue
        trace = decision['coupled']
        pick = trace['selected']
        if (type(pick) is not int or not 0 <= pick < len(trace['queues'])
                or not decision['shooting']['calibrated']):
            raise ValueError('Invalid Full policy selection')
        np.testing.assert_allclose(action, trace['queues'][pick][0], rtol=0., atol=1.e-7)
        points = np.asarray(trace['points'], dtype=float)
        if points.shape != (5, 2) or not np.all(np.abs(points) <= 1.):
            raise ValueError('Invalid target-material posterior')
        # The logged endpoint is an audit target only. Never pass it to a model.
        logged = np.asarray(decision['predicted'][0], dtype=float)
        if logged.shape != (3, 7) or not np.isfinite(logged).all():
            raise ValueError('Missing logged central prediction')
        np.testing.assert_allclose(logged, trace['selected_paths'][0][0], rtol=0., atol=1.e-7)
        rows.append((observed[k], action, points[0], logged))
    return rows


def _read_starts(path, split, case, K, T, layout):
    log = base._load(path.with_suffix('.json'))
    if (log['split'], log['mode'], log['case']) != (split, 'full', case):
        raise ValueError('Recording identity mismatch')
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as z:
        np.testing.assert_array_equal(K, z['K'])
        np.testing.assert_array_equal(T, z['T'])
        observed, actions = z['observed'], z['actions']
        rgb, depth = z['rgb'], z['depth']
        rows = _post_probe(log['plans'], observed, actions)
        # Reconstruct only the RGB-D frames preceding executed commands.
        for k in range(len(actions)):
            start = base.estimate(rgb[k], depth[k], K, T, layout, tabletop=True)
            np.testing.assert_allclose(start, observed[k], rtol=0., atol=1.e-6)
    return rows


def _forecast(starts, commands, materials, layout, weights):
    """No access to action outcomes, object properties or recorded trajectories."""
    import torch
    from coupled_lab.paddle import predict
    from .surrogate import network, pack_layout, planar

    z = np.zeros((len(starts), 3, 8))
    z[:, 0, :2] = materials
    predictions = {}
    # Only settled poses are observed. The dynamics rollout starts with zero twist.
    for name in ('v29', 'no_spin', 'full'):
        predictions[name] = planar(predict(starts, commands, layout, z, weights[name]))
    shapes = np.repeat(pack_layout(layout)[None], len(starts), axis=0)
    batch = [torch.as_tensor(x, dtype=torch.float32)
             for x in (planar(starts), commands, shapes, materials)]
    with torch.no_grad():
        for name in ('sim', 'push'):
            predictions[name] = network(weights[name])(*batch).numpy().astype(float)
    return predictions


def _check_logged(predicted, logged):
    """Check every body against the chosen GPU path, allowing FP32 differences."""
    if predicted.shape != logged.shape or not np.isfinite(logged).all():
        raise ValueError('Invalid reference predictions')
    delta = predicted-logged
    xy = np.linalg.norm(delta[..., :2], axis=-1)*1000.
    yaw = np.rad2deg(abs(np.arctan2(np.sin(delta[..., 2]), np.cos(delta[..., 2]))))
    if not (xy.max() <= XY_TOL_MM and yaw.max() <= YAW_TOL_DEG):
        raise ValueError(f'Adapted surrogate mismatch: {xy.max():.6f} mm, {yaw.max():.6f} degrees')
    return xy, yaw


def _labels(path):
    """Use the actual endpoint index, including withdrawal and settling phases."""
    log = base._load(path.with_suffix('.json'))
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as archive:
        z = {k: archive[k] for k in ('ticks', 'actions', 'command_id', 'state', 'q', 'hz',
                                     'tcp', 'paddle', 'contact', 'phase', 'observed')}
    base._evidence(z, log)
    ticks = z['ticks']
    np.testing.assert_array_equal(ticks[:len(log['plans'])], log['planner_ticks'])
    return [(z['state'][ticks[k+1], :, :7], z['state'][ticks[k], :, :7],
             z['state'][0, :, :7], z['observed'][0]) for k in range(1, len(z['actions']))]


def _drift(end, origin):
    return 1000.*np.linalg.norm(end[:, 1:, :2]-origin[:, 1:, :2], axis=-1).max(1)


def _metrics(p, truth, observed, start, measured_origin, visual_origin):
    values = _errors(p, truth)
    values['drift_mm'] = abs(_drift(p, visual_origin)-_drift(truth, measured_origin))
    values['stroke_drift_mm'] = abs(_drift(p, observed)-_drift(truth, start))
    return values


def _cohort(src, split, weights, hashes, count):
    """Run all predictions before reading PhysX labels for this cohort."""
    from .surrogate import planar

    meta = base._load(src/'manifest.json')
    names = sorted(n for n in meta['recordings'] if n.startswith('full-'))
    if (meta['split'] != split or meta['model_sha256'] != hashes['push']
            or meta['v29_sha256'] != hashes['v29'] or meta['stroke_budget'] != base.BUDGET
            or meta['hz'] != base.HZ or names != [f'full-{i:03d}' for i in range(count)]):
        raise ValueError('Incomplete Full policy cohort or changed weights')
    K, T, layout = base._scan(src/'scan.npz', meta['scan_sha256'])
    files = [src/n for n in names]
    inputs, tags, counts = [], [], []
    provenance = {'manifest.json': digest(src/'manifest.json'), 'scan.npz': meta['scan_sha256']}
    for case, path in enumerate(files):
        for file in (path.with_suffix('.npz'), path.with_suffix('.json')):
            provenance[file.name] = digest(file)
        rows = _read_starts(path, split, case, K, T, layout)
        counts.append(len(rows))
        inputs.extend(rows)
        tags.extend(dict(split=split, case=case, stroke=k+2) for k in range(len(rows)))
    if not inputs:
        return [], counts, provenance
    starts, commands, materials, logged = map(np.stack, zip(*inputs))
    predictions = _forecast(starts, commands, materials, layout, weights)
    xy, yaw = _check_logged(predictions['push'], planar(logged))
    labels = [row for path in files for row in _labels(path)]
    if len(labels) != len(tags):
        raise ValueError('Missing next-stroke endpoint')
    endpoint, before, measured_origin, visual_origin = map(np.stack, zip(*labels))
    truth = planar(endpoint)
    measured = _drift(endpoint, measured_origin)
    for j, row in enumerate(tags):
        row.update(logged_max_mm=float(xy[j].max()), logged_max_deg=float(yaw[j].max()),
                   measured_drift_mm=float(measured[j]))
    for name, p in predictions.items():
        values = _metrics(p, truth, starts, before, measured_origin, visual_origin)
        for j, row in enumerate(tags):
            row[name] = {k: float(x[j]) for k, x in values.items()}
    return tags, counts, provenance


def _summary(rows):
    """Pair errors on the same data, aggregating strokes within each layout first."""
    if not rows:
        raise ValueError('No post-probe strokes to compare')
    ids = [(r['split'], r['case']) for r in rows]
    layouts = sorted(set(ids))
    methods, means = {}, {}
    for name in METHODS:
        means[name] = {}
        all_strokes = {}
        for metric in rows[0][name]:
            values = np.array([r[name][metric] for r in rows])
            all_strokes[metric] = float(values.mean())
            means[name][metric] = np.array([values[[i == key for i in ids]].mean() for key in layouts])
        methods[name] = dict(all_strokes, layout_mean={k: float(x.mean()) for k, x in means[name].items()})
    # The same layout draws apply to every method pair and metric.
    draws = np.random.default_rng(base.SEED).integers(len(layouts), size=(base.BOOTSTRAP, len(layouts)))
    paired = {}
    for a, b in combinations(METHODS, 2):
        comparison = {}
        for metric, x in means[a].items():
            gain = x-means[b][metric]
            interval = np.percentile(gain[draws].mean(1), [2.5, 97.5])
            comparison[metric] = dict(mean=float(gain.mean()), ci95=interval.tolist(),
                                      better=int((gain > 0).sum()), layouts=len(layouts))
        paired[a+'_vs_'+b] = comparison
    return methods, paired, len(layouts)


def evaluate(root):
    """Shadow forecasts on V32 Full strokes only, using the CPU throughout."""
    import torch
    from recursive_lab.model import without_spin

    torch.set_num_threads(1)
    root = Path(root)
    paths = dict(v29=V29_WEIGHTS, full=root/'model/weights.npz',
                 sim=root/'sim/weights.npz', push=root/'push/weights.npz')
    hashes = {k: digest(p) for k, p in paths.items()}
    weights = {k: load(p) for k, p in paths.items()}
    weights['no_spin'] = without_spin(weights['full'])
    rows, counts, sources = [], {}, {}
    for split in COHORTS:
        subset, counts[split], sources[split] = _cohort(
            root/'robot'/split, split, weights, hashes, SPLITS[split][1])
        rows.extend(subset)
    methods, paired, layouts = _summary(rows)
    return dict(policy='full', layouts=layouts, recorded_layouts=sum(map(len, counts.values())),
                strokes=len(rows), strokes_per_layout=counts, methods=methods, paired=paired,
                sources=sources, weights_sha256=hashes, cases=rows,
                max_replay_mm=max(r['logged_max_mm'] for r in rows),
                max_replay_deg=max(r['logged_max_deg'] for r in rows),
                models=dict(v29='V29 dynamics', full='V31 dynamics with spin correction',
                            no_spin='V31 dynamics without the angular correction',
                            sim='Simulation-only surrogate', push='Adapted surrogate used by Full'),
                scope='Fixed-command endpoint errors on post-probe strokes selected and '
                      'executed by Full. Alternative policy performance remains untested.',
                inputs='RGB-D settled start, zero twist, command, scanned shape and central '
                       'target material point. Other bodies use the neutral material code.',
                labels='PhysX poses at ticks[k+1]. The dynamics model approximates the complete '
                       'Franka stroke and settling interval with a one-second paddle rollout.',
                metrics='Target XY in mm and wrapped yaw in degrees. Neighbor error is mean XY. '
                        'Drift is absolute error in the larger neighbor displacement from reset. '
                        'Stroke drift uses each action start. Predictions use measured RGB-D '
                        'origins and labels use PhysX origins.',
                bootstrap=dict(draws=base.BOOTSTRAP, seed=base.SEED,
                               unit='Average within layout then resample paired layouts. '
                                    'Left minus right. Positive favors right. 95% percentile CI.'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    save(root/'scores/shadow.json', evaluate(root))
