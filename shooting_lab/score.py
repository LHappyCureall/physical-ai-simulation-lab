"""Paired V31 blind forecasts, collision cohorts and 200 ms local diagnostics."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from adjoint_lab.score import FIELDS, _free, secant_momentum
from constrained_lab.separate import repair
from implicit_lab.predict import inputs
from implicit_lab.score import average
from object_lab.check import validate
from object_lab.diagnostics import paired
from object_lab.model import CENTER, WIDTH
from object_lab.score import save
from pose_lab.score import project, window
from recursive_lab.model import inputs as rigid
from spatial_lab.score import impacts, summarize
from . import predict


KEYS = (*predict.KEYS, 'local')
COMPARISONS = (('v29', 'control'), ('v29', 'full'), ('control', 'full'),
               ('no_spin', 'full'), ('v29', 'equal'), ('full', 'equal'))


def equal_readout(outputs, layout, z):
    """Fixed 50:50 readout at each instant. Neither input trajectory is reset."""
    mass = CENTER[0]+WIDTH[0]*z[..., 0].clip(-1., 1.)
    merged = average([outputs['v29'], outputs['full']])
    return repair(project(merged, layout), layout, mass)


def _paired(rows):
    comparisons = {}
    for a, b in COMPARISONS:
        left, right = rows[a], rows[b]
        diff = {k: paired(left[k]['per_world'], right[k]['per_world'])
                for k in (*FIELDS, 'secant_L_error_Nms')}
        for k in FIELDS:
            diff['last_six_'+k] = paired(left['last_six'][k]['per_world'],
                                         right['last_six'][k]['per_world'])
        if left['impacts'].keys() != right['impacts'].keys():
            raise ValueError('Mismatched impact counts')
        for number, group in left['impacts'].items():
            other = right['impacts'][number]
            if group['world_ids'] != other['world_ids']:
                raise ValueError('Impact cohorts do not match')
            for unit in ('mm', 'deg'):
                diff[f'impact_{number}_{unit}'] = paired(group['by_world_'+unit],
                                                          other['by_world_'+unit])
        comparisons[a+'_vs_'+b] = diff
    return comparisons


def evaluate(root, key):
    root = Path(root)
    torch.set_num_threads(1)
    if key == 'local':
        from . import local
        return local.evaluate(root)
    if key not in predict.KEYS:
        raise ValueError(key)
    src = predict.source(root, key)
    meta = validate(src/'data', key)
    with np.load(src/f'data/{key}.npz', allow_pickle=False) as archive:
        truth = archive['state'][:, 12::12, :, :7]
        pair = archive['pair']
    first, second, events = window(pair), window(pair, True), impacts(pair)
    start, _, layout, _, z = inputs(src, key)
    outputs, hashes, rows = {}, {}, {}
    for name in predict.METHODS:
        outputs[name], info = predict.archived(root, key, name, truth.shape)
        hashes[name] = info['sha256']
    outputs['equal'] = equal_readout(outputs, layout, z)
    _, shape = rigid(start, layout, z)
    inertia = shape[-2].numpy()
    reference = secant_momentum(start, truth, inertia)
    for name, pred in outputs.items():
        row = summarize(pred, truth, layout, first, second, events, False)
        _free(row, pred, truth, events, start, inertia, reference)
        rows[name] = row
        print(key, name, round(row['xyz_mm']['mean'], 3), round(row['angle_deg']['mean'], 3),
              flush=True)
    return dict(capture=meta, archives=hashes, methods=rows, repeat_worlds=len(second[0]),
                paired=_paired(rows),
                bootstrap='Left minus right. Paired worlds, 10000 resamples, seed 18117, 95% percentile CI.',
                impacts='Pair impulse above 0.001 N s after 12 quiet ticks. Next 10 samples, full windows only.',
                equal='50:50 v29/full position and chordal rotation mean, then projection and pair repair.',
                no_spin='V31 full checkpoint with angular residual disabled. The fine-tuned contact MLP remains.',
                secant='10 Hz spin angular momentum proxy in N m s, midpoint inferred inertia and principal '
                       'rotation per 100 ms on both paths. Fast turns may alias.')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--keys', nargs='+', choices=KEYS, default=KEYS)
    args = cli.parse_args()
    for key in args.keys:
        save(args.root/f'scores/{key}.json', evaluate(args.root, key))
