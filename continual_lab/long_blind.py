"""Independent V50 eight-body physics inputs. Expert rollout uses only the probe, reset and commands."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from implicit_lab.predict import inputs
from object_lab.check import validate
from object_lab.protocol import SPLITS
from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest, WEIGHTS
from sequence_lab.long_blind import forecast
from sequence_lab.long_cache import EXPERTS, fingerprints

KEY = 'c50blind'
CONFIRM = 'c50confirm'


def archive(root, *, replay=False, publish=False, key=KEY):
    torch.set_num_threads(1)
    if key not in (KEY, CONFIRM):
        raise ValueError('Unexpected V50 test split')
    file = root/'physics.npz'
    report = file.with_suffix('.json')
    if publish and (file.exists() or report.exists()):
        raise FileExistsError(file)
    source = validate(root/'data', key)
    worlds, bodies, seconds, seed = SPLITS[key]
    meta = dict(key=key, seed=seed, source=source['sha256'], encoder=_digest(WEIGHTS),
                experts=fingerprints(), hz=10, device='cpu')
    forecasts, rows = {}, {}
    if replay or publish:
        initial, forces, layout, _, z = inputs(root, key)
        for name in EXPERTS:
            forecasts[name], rows[name] = forecast(initial, forces, layout, z, name, 'cpu')
            print(key, name, rows[name], flush=True)
        if publish:
            np.savez_compressed(file, **forecasts)
            save(report, dict(**meta, torch=str(torch.__version__), stats=rows, sha256=_digest(file)))
    log = read(report)
    if any(log[k] != v for k, v in meta.items()) or log['sha256'] != _digest(file):
        raise ValueError('Unverified expert or physics archive')
    if replay:
        compare(rows, log['stats'], 'solver diagnostics')
    with np.load(file, allow_pickle=False) as data:
        paths = {k: data[k].astype('d') for k in EXPERTS}
    for name, path in paths.items():
        row = log['stats'][name]
        if (path.shape != (worlds, seconds*10, bodies, 7) or not np.isfinite(path).all()
                or not row['steps'] == row['solves'] == worlds*seconds*60
                or not 0 <= row['unconverged'] <= row['loose'] <= row['solves']):
            raise ValueError('Invalid blind forecast')
        np.testing.assert_allclose(np.linalg.norm(path[..., 3:], axis=-1), 1., atol=2.e-5)
        if replay:
            np.testing.assert_allclose(forecasts[name], path, atol=1.e-6, rtol=1.e-6)
    return paths, _digest(report)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--key', choices=(KEY, CONFIRM), default=KEY)
    args = parser.parse_args()
    archive(args.root, publish=args.publish, replay=True, key=args.key)
