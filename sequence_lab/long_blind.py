"""Post-training replication on fresh eight-body worlds under a frozen protocol."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from coupled_lab.model import rollout
from fidelity_lab import predict
from implicit_lab.predict import inputs
from object_lab.protocol import SPLITS
from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.score import distance
from recursive_lab.pack import WEIGHTS, _digest
from .long_cache import EXPERTS, FROZEN, fingerprints
from .long_score import checkpoints, readouts, summarize

KEY = 's38blind'


def forecast(initial, force, layout, z, name, device):
    result, info = rollout(initial, force, layout, predict.weights(FROZEN, name), z,
                           mode='adaptive', stats=True, device=device)
    return result.astype('f'), info


def sources(root):
    return dict(source=_digest(root/f'data/{KEY}.npz'), encoder=_digest(WEIGHTS),
                training=_digest(root/'training.json'), **fingerprints())


def run(root, publish=False, replay=False, device='cuda'):
    torch.set_num_threads(1)
    if device == 'cuda' and (publish or replay):
        torch.cuda.set_per_process_memory_fraction(.08)
    models = checkpoints(root)
    directory = root/'predictions'
    target = root/'blind.json'
    if publish:
        if target.exists():
            raise FileExistsError(target)
        directory.mkdir(exist_ok=False)
    initial, force, layout, _, z = inputs(root, KEY)
    worlds, n, length, seed = SPLITS[KEY]
    shape = (worlds, 10*length, n, 7)
    hashes = sources(root)
    heads, provenance = {}, {}
    for name in EXPERTS:
        path = directory/f'{KEY}_{name}.npz'
        if publish or replay:
            result, stats = forecast(initial, force, layout, z, name, device)
            print(name, stats, flush=True)
        if publish:
            np.savez_compressed(path, poses=result)
            save(path.with_suffix('.json'), dict(sha256=_digest(path), inputs=hashes, seed=seed,
                 hz=10, method=name, stats=stats, torch=str(torch.__version__), device=device))
        meta = read(path.with_suffix('.json'))
        if (meta['inputs'] != hashes or meta['sha256'] != _digest(path) or meta['seed'] != seed
                or meta['hz'] != 10 or meta['method'] != name):
            raise ValueError('Source or trajectory changed')
        with np.load(path, allow_pickle=False) as data:
            heads[name] = data['poses'].astype('d')
        p = heads[name]
        row = meta['stats']
        ticks = worlds*length*60
        if (p.shape != shape or not np.isfinite(p).all() or row['steps'] != ticks
                or row['solves'] != ticks or not 0 <= row['unconverged'] <= row['loose'] <= ticks):
            raise ValueError('Invalid forecast or iteration counts')
        np.testing.assert_allclose(np.linalg.norm(p[..., 3:], axis=-1), 1., atol=2.e-5)
        if replay:
            compare(stats, row, name)
            if any(d.max() > 1.e-3 for d in distance(p, result)):
                raise ValueError('Blind forecast replay failed')
        provenance[name] = meta['sha256']
    paths = readouts(models, heads, initial, force, layout, z)
    score = summarize(root/'data', KEY, paths, layout, provenance)
    report = dict(split=KEY, seed=seed, inputs=hashes, results=score,
                  bootstrap='Baseline minus memory, 10000 paired world resamples, seed 18117, 95% percentile CI')
    if publish:
        save(target, report)
    else:
        compare(report, read(target), KEY)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--publish', action='store_true', help='Generate forecasts and scores once')
    mode.add_argument('--replay', action='store_true', help='Regenerate both 84 s trajectories')
    cli.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = cli.parse_args()
    run(args.root, args.publish, args.replay, args.device)
