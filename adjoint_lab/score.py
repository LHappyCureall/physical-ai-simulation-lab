"""Audit 10 Hz open-loop predictions against new independent Isaac Sim trajectories."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from constrained_lab.separate import repair
from implicit_lab.predict import inputs
from implicit_lab.score import average
from object_lab.check import validate
from object_lab.diagnostics import paired
from object_lab.model import CENTER, WIDTH
from object_lab.score import save
from pose_lab.score import distance, project, window
from recursive_lab.model import inputs as rigid
from spatial_lab.score import impacts, summarize
from unified_lab.shapes import catalog, offsets
from . import predict


KEYS = predict.KEYS
FIELDS = ('xyz_mm', 'angle_deg')


def equal_readout(outputs, layout, z):
    """Prespecified 50:50 mean followed by rigid projection. No feedback to either branch."""
    mass = CENTER[0]+WIDTH[0]*z[..., 0].clip(-1., 1.)
    mixed = average([outputs['v27'], outputs['full']])
    return repair(project(mixed, layout), layout, mass)


def secant_momentum(start, poses, inertia):
    """Estimate world-frame spin angular momentum from consecutive 10 Hz poses.

    Interpolate halfway along the principal rotation and apply inferred inertia
    in that frame. Rotations above pi in 100 ms alias, and within-bin reversals
    are unresolved. Apply this same estimator to predictions and references.
    """
    q = np.concatenate((start[:, None, :, 3:7], poses[..., 3:7]), axis=1)
    R = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)
    relative = R[:, 1:]@R[:, :-1].swapaxes(-2, -1)
    phi = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
    half = Rotation.from_rotvec(.5*phi).as_matrix().reshape(relative.shape)@R[:, :-1]
    omega = 10.*phi.reshape(*relative.shape[:-1], 1)
    return (half@inertia[:, None]@half.swapaxes(-1, -2)@omega)[..., 0]


def _free(row, pred, truth, events, start, inertia, reference):
    xyz, ang = distance(pred, truth)
    row['six_second_mm'] = xyz.mean((0, 2)).reshape(-1, 60).mean(1).tolist()
    row['last_six'] = {}
    for key, value in zip(FIELDS, (xyz, ang)):
        per_world = value[:, -60:].mean((1, 2))
        row['last_six'][key] = dict(mean=float(per_world.mean()), per_world=per_world.tolist())
    for number, group in row['impacts'].items():
        worlds = events[number]
        group['world_ids'] = [i for i, _ in worlds]
        group['by_world_mm'] = [float(xyz[i, j:j+10].mean()) for i, j in worlds]
    proxy = secant_momentum(start, pred, inertia)
    error = np.linalg.norm(proxy-reference, axis=-1).mean((1, 2))
    row['secant_L_error_Nms'] = dict(mean=float(error.mean()), per_world=error.tolist())


def _arm(row, pred, truth, hit):
    xyz, ang = distance(pred[:, -1], truth[:, -1])
    row.update(neighbor_mm=float(xyz[:, 1:].mean()), target_per_world_mm=xyz[:, 0].tolist(),
               target_per_world_deg=ang[:, 0].tolist(), contact_target_mm=float(xyz[hit, 0].mean()),
               contact_target_deg=float(ang[hit, 0].mean()))


def _paired(rows, hit=None):
    pairs = [('v27', 'control'), ('v27', 'full'), ('control', 'full')]
    if hit is None:
        pairs += [('v27', 'equal'), ('full', 'equal')]
    out = {}
    for a, b in pairs:
        left, right = rows[a], rows[b]
        diff = {k: paired(left[k]['per_world'], right[k]['per_world']) for k in FIELDS}
        if hit is None:
            for k in FIELDS:
                diff['last_six_'+k] = paired(left['last_six'][k]['per_world'],
                                             right['last_six'][k]['per_world'])
            field = 'secant_L_error_Nms'
            diff[field] = paired(left[field]['per_world'], right[field]['per_world'])
            for number, group in left['impacts'].items():
                other = right['impacts'][number]
                if group['world_ids'] != other['world_ids']:
                    raise ValueError('Impact cohorts do not match')
                for unit in ('mm', 'deg'):
                    diff[f'impact_{number}_{unit}'] = paired(group['by_world_'+unit],
                                                              other['by_world_'+unit])
        else:
            for unit in ('mm', 'deg'):
                field = 'target_per_world_'+unit
                before, after = np.asarray(left[field]), np.asarray(right[field])
                diff['target_'+unit] = paired(before, after)
                diff['contact_target_'+unit] = paired(before[hit], after[hit])
        out[a+'_vs_'+b] = diff
    return out


def evaluate(root, key):
    if key not in KEYS:
        raise ValueError(key)
    root = Path(root)
    torch.set_num_threads(1)
    src = predict.source(root, key)
    meta = validate(src/'data', key)
    with np.load(src/f'data/{key}.npz', allow_pickle=False) as archive:
        truth = archive['state'][:, 12::12, :, :7]
        pair = archive['pair']
        ids = archive['ids']
    free = key in predict.FREE
    first, second, events = window(pair), window(pair, True), impacts(pair)
    outputs, hashes, rows = {}, {}, {}
    for name in predict.METHODS:
        outputs[name], info = predict.archived(root, key, name, truth.shape)
        hashes[name] = info['sha256']
    result = dict(capture=meta, archives=hashes, methods=rows, repeat_worlds=len(second[0]),
                  bootstrap='Left minus right. Paired worlds, 10000 resamples, seed 18117, 95% percentile CI.')
    if free:
        start, _, layout, _, z = inputs(src, key)
        outputs['equal'] = equal_readout(outputs, layout, z)
        _, shape = rigid(start, layout, z)
        inertia = shape[-2].numpy()
        reference = secant_momentum(start, truth, inertia)
        hit = None
        result.update(
            impacts='Pair impulse above 0.001 N s after 12 quiet ticks. Next 10 samples, full windows only.',
            equal='50:50 v27/full position and chordal rotation mean, then projection and pair repair.',
            secant='10 Hz spin angular momentum proxy in N m s, midpoint inferred inertia and principal '
                   'rotation per 100 ms on both paths. Fast turns may alias.')
    else:
        layout = [offsets(catalog()[i]) for i in ids[0]]
        hit = (pair > .001).any((1, 2, 3))
        if not hit.any():
            raise ValueError('Expected at least one object-object contact')
        result.update(contact_worlds=int(hit.sum()), contact_ids=np.flatnonzero(hit).tolist())
    for name, pred in outputs.items():
        row = summarize(pred, truth, layout, first, second, events, not free)
        if free:
            _free(row, pred, truth, events, start, inertia, reference)
        else:
            _arm(row, pred, truth, hit)
        rows[name] = row
        print(key, name, round(row['xyz_mm']['mean'], 3), round(row['angle_deg']['mean'], 3),
              flush=True)
    result['paired'] = _paired(rows, hit)
    return result


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--keys', nargs='+', choices=KEYS, default=KEYS)
    args = cli.parse_args()
    for key in args.keys:
        save(args.root/f'scores/{key}.json', evaluate(args.root, key))
