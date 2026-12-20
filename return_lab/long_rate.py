"""Check the 10 Hz spin proxy against logged 120 Hz angular velocities."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from implicit_lab.predict import inputs
from object_lab.diagnostics import paired
from object_lab.model import CENTER, WIDTH
from object_lab.score import save
from passage_lab import long_score as v46
from passage_lab.long_motion import strata
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest
from refine_lab import long_score as v42
from .long_blind import KEY, archive
from .long_memory import verify
from .long_score import LABELS, hypotheses, pack
from .long_train import PRIOR, SCALE, SEEDS, checkpoints, inertia, momentum


def measured(state, tensor):
    """Mean R I R^T omega on the same intervals as the scored orientation secants."""
    worlds, ticks, bodies, _ = state.shape
    if (ticks-1) % 12 or ticks < 25 or tensor.shape != (worlds*bodies, 3, 3):
        raise ValueError('Expected complete 120 Hz records, reset and one inertia per body')
    values = []
    for row, moment in zip(state, tensor.numpy().reshape(worlds, bodies, 3, 3)):
        # The 10 Hz readout starts at 0.1 s. Its first scored increment ends at 0.2 s.
        q = row[12:, :, 3:7]
        rotation = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:2], 3, 3)
        world = rotation@moment@rotation.swapaxes(-2, -1)
        angular = (world@row[12:, :, 10:13, None])[..., 0]
        midpoint = .5*(angular[:-1]+angular[1:])
        values.append(midpoint.reshape(-1, 12, bodies, 3).mean(1))
    return pack(np.stack(values))


@torch.no_grad()
def audit(root, publish=False):
    torch.set_num_threads(1)
    target = root/'velocity.json'
    if publish and target.exists():
        raise FileExistsError(target)
    heads, digest = archive(root)
    initial, force, _, _, z = inputs(root, KEY)
    with np.load(root/f'data/{KEY}.npz', allow_pickle=False) as d:
        tensor = inertia(d['ids'], z)
        state = d['state'].astype('d')
        truth = torch.from_numpy(state[:, 12::12, :, 3:7])
        repeat = v42.repeated_bodies(d['pair'])
        # These mass labels enter only the independent velocity reference.
        label = np.zeros_like(z, dtype='d')
        label[..., 0] = (d['props'][..., 0].astype('d')-CENTER[0])/WIDTH[0]
        logged = measured(state, inertia(d['ids'], label))
    inferred = measured(state, tensor)
    masks = dict(all=np.ones_like(repeat[:, 1:]), repeated=repeat[:, 1:],
                 rapid=strata(truth, repeat)['rapid'])

    def summarize(value):
        result = {}
        for key, ref in [('known_mass', logged), ('inferred_mass', inferred)]:
            diff = (value-ref).norm(dim=-1).numpy()/SCALE
            error = diff.reshape(len(state), state.shape[2], -1).transpose(0, 2, 1)
            for name, mask in masks.items():
                result[f'{key}_{name}'] = (error*mask).sum((1, 2))/mask.sum((1, 2))
        return result

    rows = dict(observed_secant=summarize(momentum(pack(truth), tensor)))
    memory = v42.base_models(v42.OLD)['memory']
    predictions = hypotheses(heads, initial, force, z, tensor, memory, v46.checkpoints(PRIOR),
                             checkpoints(root), verify(root))
    for name, q in predictions:
        rows[name] = summarize(momentum(q.double(), tensor))
    for name in LABELS[1:]:
        seeds = v46.SEEDS if name in ('after_one', 'v46', 'old_head') else SEEDS
        rows[name] = {m: np.mean([rows[f'{name}_{s}'][m] for s in seeds], axis=0)
                      for m in rows['hold']}
    means = {k: {m: float(v.mean()) for m, v in rows[k].items()} for k in ('observed_secant', *LABELS)}
    effects = {k: {m: paired(v, rows['full'][m]) for m, v in rows[k].items()} for k in LABELS[:-1]}
    report = dict(exploratory=True, physics=digest, scores=_digest(root/'scores.json'),
                  method='Trapezoidal mean from logged 120 Hz omega, unit mN m s.',
                  means=means, baseline_minus_full=effects,
                  per_world={k: {m: v.tolist() for m, v in row.items()} for k, row in rows.items()})
    for name in ('observed_secant', 'v46', 'full', 'after_one'):
        print(name, means[name], flush=True)
    if publish:
        save(target, report)
    else:
        compare(report, read(target), 'V48 120 Hz velocity reference')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    audit(args.root, args.publish)
