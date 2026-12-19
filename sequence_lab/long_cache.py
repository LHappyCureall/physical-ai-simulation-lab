"""Generate blind, full-duration V31/V33 trajectories for V37–38 readout training."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from adjoint_lab.train import MANIFEST
from coupled_lab.engine import Engine
from coupled_lab.model import diagnostics
from fidelity_lab import predict
from object_lab.score import save
from recursive_lab.engine import material, mv, transform
from recursive_lab.model import network, poses
from recursive_lab.pack import _digest, load
from unified_lab.shapes import catalog, offsets

REFERENCE = Path(__file__).resolve().parents[1]/'reference'
SOURCE = REFERENCE/'coupled/training'
FROZEN = REFERENCE/'fidelity'
EXPERTS = ('v31', 'full')


def fingerprints():
    if _digest(SOURCE/'manifest.json') != MANIFEST:
        raise ValueError('V27 training manifest changed')
    return dict(manifest=MANIFEST, **{k: _digest(predict.checkpoint(FROZEN, k)) for k in EXPERTS})


def training_data():
    """Same world order for both frozen predictors. Training and validation never mix."""
    fingerprints()
    parts = [load(SOURCE, k) for k in ('i27train', 'i27val')]
    if np.intersect1d(parts[0]['ids'], parts[1]['ids']).size:
        raise ValueError('Training and validation shapes overlap')
    return {k: np.concatenate([d[k] for d in parts]) for k in ('ids', 'z', 'state', 'force')}


@torch.no_grad()
def forecast(initial, ids, z, forces, weights, device):
    """Vectorized adaptive rollouts with different tile geometries in each scene.

    Force commands are already sampled at 60 Hz in the packed archive.
    Only the initial state is passed here. No later pose is available to the solver.
    """
    src = initial.shape
    if len(src) != 3 or src[1:] != (4, 13) or forces.shape != (src[0], 4320, 4, 3):
        raise ValueError('Expected four-body, 72 s sequences')
    tiles = [offsets(x) for x in catalog()]
    bank = np.stack([np.pad(x, ((0, 7-len(x)), (0, 0))) for x in tiles])
    masks = np.arange(7) < np.array([len(x) for x in tiles])[:, None]
    def tensor(x):
        return torch.tensor(x, device=device, dtype=torch.float64)

    cells = tensor(bank[ids])
    mask = torch.tensor(masks[ids], device=device)
    body = cells, mask, *material(cells, mask, tensor(z))
    rot = Rotation.from_quat(initial[..., 3:7].reshape(-1, 4)).as_matrix().reshape(*src[:2], 3, 3)
    x, r = tensor(initial), tensor(rot)
    carry = [x[..., :3].clone(), r, x[..., 7:10].clone(), mv(transform(r, body[-2]), x[..., 10:])]
    solver = Engine(4, device, torch.float64)
    net = network(weights).to(device)
    actions = tensor(forces)
    command = actions[:, 0].clone()

    def step():
        next_state, report = solver.step(carry, command, body, net, mode='adaptive', diagnostics=True)
        return next_state, diagnostics(report).sum(0)

    if device == 'cuda':
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            state, diag = step()

    positions, rotations = [], []
    totals = torch.zeros(8, dtype=torch.float64, device=device)
    for i, u in enumerate(actions.unbind(1), 1):
        command.copy_(u)
        if device == 'cuda':
            graph.replay()
        else:
            state, diag = step()
        for dst, value in zip(carry, state):
            dst.copy_(value)
        totals += diag
        if i % 6 == 0:
            positions.append(carry[0].clone())
            rotations.append(carry[1].clone())
        if i % 720 == 0:
            print(i, 'ticks, unconverged', int(totals[2].item()), flush=True)
    output = poses(torch.stack(positions, 1).cpu().numpy(), torch.stack(rotations, 1).cpu().numpy())
    if not np.isfinite(output).all():
        raise ValueError('Invalid blind rollout')
    steps = len(initial)*forces.shape[1]
    start, residual, bad, points, multi, outer, inner, loose = totals.tolist()
    stats = dict(ticks=steps, initial_mean=start/steps, residual_mean=residual/steps,
                 unconverged=int(bad), loose=int(loose), pair_points=int(points),
                 multi_pairs=int(multi), newton=int(outer), pcg=int(inner))
    return output.astype('f'), stats


def generate(dest, device):
    torch.set_num_threads(1)
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.08)
    dest.mkdir(parents=True, exist_ok=False)
    data = training_data()
    meta = dict(inputs=fingerprints(), device=device, torch=str(torch.__version__), hz=10, experts={})
    for name in EXPERTS:
        path = dest/f'{name}.npy'
        result, stats = forecast(data['state'][:, 0], data['ids'], data['z'], data['force'],
                                 predict.weights(FROZEN, name), device)
        np.save(path, result, allow_pickle=False)
        meta['experts'][name] = dict(sha256=_digest(path), solver=stats)
        print(name, stats, flush=True)
    save(dest/'metadata.json', meta)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    cli.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = cli.parse_args()
    generate(args.cache, args.device)
