"""Recompute published metrics and independently check archived forecasts and MPC."""
from argparse import ArgumentParser
from pathlib import Path

import torch
from object_lab.observations import digest
from pose_lab.audit import compare, read
from pose_lab.score import distance
from . import predict, score, selection

CHECKS = ('training', 'forecasts', *predict.KEYS, 'local', 'vision', 'arm32test', 'robot', 'shadow', 'followup')


def sources(root):
    folders = ('data', 'robot', 'model', 'control', 'predictions', 'confirm', 'sim', 'push', 'followup')
    return {p.relative_to(root).as_posix(): digest(p) for folder in folders
            for p in sorted((root/folder).rglob('*')) if p.suffix in ('.npz', '.json', '.png')}


def replay(root, full=False, keys=predict.KEYS, methods=predict.METHODS):
    from object_lab.protocol import SPLITS
    for key in keys:
        batch, n, seconds, _ = SPLITS[key]
        for name in methods:
            truth, meta = predict.archived(root, key, name, (batch, seconds*10, n, 7))
            pred, info = predict.run(root, key, name, meta['device'], short=not full)
            xyz, angle = distance(pred.astype('d'), truth[:, :pred.shape[1]])
            if xyz.max() > 1.e-3 or angle.max() > 1.e-3:
                raise ValueError(f'Forecast mismatch {key} {name} {xyz.max()} mm {angle.max()} deg')
            if full:
                compare(info, meta['stats'], f'{key}.{name}')
            print('Replayed', key, name, pred.shape[1], 'frames', flush=True)


def measure(root, key, gpu=False):
    if key == 'followup':
        from .check_arm import evaluate_both
        return evaluate_both(root/'followup', root/'push/weights.npz', gpu=gpu)
    if key == 'robot':
        from .arm_score import evaluate_both
        return evaluate_both(root/'robot', root/'push/weights.npz', gpu=gpu)
    if key == 'arm32test':
        from .paddle import evaluate
    elif key == 'shadow':
        from .shadow import evaluate
    elif key == 'local':
        from .local import evaluate
    elif key == 'vision':
        from .vision import evaluate
    else:
        return score.evaluate(root, key)
    return evaluate(root)


def audit(root, keys, full=False, gpu=False):
    torch.set_num_threads(1)
    compare(sources(root), read(root/'sources.json'), 'inputs')
    for key in keys:
        if key == 'training':
            selection.selection(root)
            from .fit import audit as accelerator
            for name in ('sim', 'push'):
                accelerator(root/name)
        elif key == 'forecasts':
            replay(root, full)
        else:
            compare(measure(root, key, gpu), read(root/f'scores/{key}.json'), key)
        print('Verified', key, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--keys', nargs='+', choices=CHECKS, default=CHECKS)
    cli.add_argument('--full', action='store_true', help='Regenerate complete open-loop forecasts')
    cli.add_argument('--gpu', action='store_true', help='Also replay GPU searches and trajectory adjoints')
    args = cli.parse_args()
    audit(args.root, args.keys, args.full, args.gpu)
