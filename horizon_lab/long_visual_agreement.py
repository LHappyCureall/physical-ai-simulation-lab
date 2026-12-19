"""Post hoc diagnosis of unnecessary angular corrections during visual replay."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.score import distance
from recursive_lab.pack import _digest
from sequence_lab.long_cache import EXPERTS, FROZEN
from sequence_lab.long_score import checkpoints as earlier
from .long_score import OLD, SEEDS, checkpoints
from .long_visual import trajectories
from .long_visual_inputs import RATES, SPLIT, initial_data, load


def diagnose(root):
    torch.set_num_threads(1)
    layout, updates, physical = load(root)
    initial, force, z = initial_data()
    models = {run: checkpoints(root, run) for run in SEEDS}
    memory = earlier(OLD)['memory']
    result = dict(source=_digest(root/'visual_scores.json'), threshold_deg=1., rates={})
    for hz in RATES:
        disagreement = distance(*(physical[f'{k}_{hz}'] for k in EXPERTS))[1]
        paths = trajectories(layout, updates, physical, initial, force, z, hz, memory, models)
        with np.load(FROZEN/f'data/{SPLIT}.npz', allow_pickle=False) as data:
            truth = data['state'][:8, 12::12, :, :7]
        row = {}
        for label, mask in [('near', disagreement <= 1.), ('far', disagreement > 1.)]:
            metrics = {}
            for method in ('equal', 'memory', 'local', 'graph'):
                group = [paths[method]] if method in ('equal', 'memory') else [
                    paths[f'{run}_{method}'] for run in SEEDS]
                def mean_angle(reference):
                    return float(np.mean([distance(p, reference)[1][mask] for p in group])) if mask.any() else None
                metrics[method] = dict(offset_from_equal_deg=mean_angle(paths['equal']),
                                       error_deg=mean_angle(truth))
            row[label] = dict(body_frames=int(mask.sum()), methods=metrics)
        result['rates'][str(hz)] = row
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    path = args.root/'visual_agreement.json'
    if args.publish:
        if path.exists():
            raise FileExistsError(path)
        save(path, diagnose(args.root))
    else:
        compare(diagnose(args.root), read(path), 'visual agreement')
