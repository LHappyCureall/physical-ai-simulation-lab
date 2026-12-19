"""Verify V33–V34 inputs, checkpoint selection, predictions and controller decisions."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from object_lab.observations import digest
from object_lab.protocol import SPLITS
from pose_lab.audit import compare, read
from pose_lab.score import distance
from . import predict, score, selection


CHECKS = ('training', 'forecasts', *predict.KEYS, 'local', 'vision', 'paddle', 'robot',
          'followup', 'refit', 'diagnosis')


def sources(root):
    """Hash benchmark inputs and raw recordings separately from derived score files."""
    root = Path(root)
    folders = ('data', 'confirm', 'model', 'control', 'predictions', 'robot', 'followup', 'refit')
    return {p.relative_to(root).as_posix(): digest(p) for folder in folders
            for p in sorted((root/folder).rglob('*')) if p.is_file() and p.suffix in ('.npz', '.json', '.png')}


def replay(root, full=False, keys=predict.KEYS, methods=predict.METHODS):
    """Verify every archive, then predict the first 100 ms or the complete trajectory on CPU."""
    root = Path(root)
    torch.set_num_threads(1)
    for key in keys:
        batch, n, seconds, _ = SPLITS[key]
        shape = (batch, seconds*10, n, 7)
        for name in methods:
            archive, meta = predict.archived(root, key, name, shape)
            pred, info = predict.run(root, key, name, 'cpu', short=not full)
            expected = archive if full else archive[:, :1]
            if pred.shape != expected.shape or not np.isfinite(pred).all():
                raise ValueError(f'Invalid replay for {key} {name}')
            xyz, angle = distance(pred.astype(float), expected)
            if xyz.max() > 1.e-3 or angle.max() > 1.e-3:
                raise ValueError(f'Forecast mismatch {key} {name} {xyz.max()} mm {angle.max()} deg')
            if full:
                compare(info, meta['stats'], f'{key}.{name}')
            print('Replayed', key, name, pred.shape[1], 'frames', flush=True)


def measure(root, key, gpu=False):
    root = Path(root)
    if key == 'diagnosis':
        from .diagnosis import evaluate
        return evaluate(root)
    if key in ('robot', 'followup', 'refit'):
        from .arm_score import evaluate_both
        study = {'robot': False, 'followup': True, 'refit': 'refit'}[key]
        return evaluate_both(root/key, root/'model/weights.npz', gpu=gpu, followup=study)
    if key in ('paddle', 'arm34test'):
        from .paddle import evaluate
        return evaluate(root)
    if key == 'vision':
        from .vision import evaluate
        return evaluate(root)
    return score.evaluate(root, key)


def audit(root, keys=CHECKS, full=False, gpu=False):
    root = Path(root)
    torch.set_num_threads(1)
    compare(sources(root), read(root/'sources.json'), 'inputs')
    for key in keys:
        if key == 'training':
            selection.selection(root)
        elif key == 'forecasts':
            replay(root, full)
        else:
            label = 'paddle' if key == 'arm34test' else key
            compare(measure(root, key, gpu), read(root/f'scores/{label}.json'), label)
        print('Verified', key, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--keys', nargs='+', choices=(*CHECKS, 'arm34test'), default=CHECKS)
    cli.add_argument('--full', action='store_true', help='Regenerate all open-loop frames on CPU')
    cli.add_argument('--gpu', action='store_true', help='Also regenerate the GPU searches and native robot forecasts')
    args = cli.parse_args()
    audit(args.root, args.keys, args.full, args.gpu)
