"""Prepare 60 Hz V23 or V25 training sequences and frozen, probe-only identification codes."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np

from object_lab.check import validate
from object_lab.model import free_sensor, identify
from object_lab.protocol import SPLITS, make
from spatial_lab.model import load as load_weights


WEIGHTS = Path(__file__).resolve().parents[1]/'reference/spatial/model/weights.npz'
KEYS = ('r23train', 'r23val')
SUPPORTED = KEYS+('i25train', 'i25val', 'i27train', 'i27val')
SHARD = 48
MAX_BYTES = 40_000_000


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _chunks(key):
    worlds = SPLITS[key][0]
    for start in range(0, worlds, SHARD):
        yield f'{key}-{start//SHARD:03d}.npz', start, min(worlds, start+SHARD)


def _average(f):
    # The 60 Hz interval must retain the original integrated impulse.
    return (f[:, ::2]+f[:, 1::2])*.5


def _source(src, key, weights):
    worlds, n, seconds, _ = SPLITS[key]
    with np.load(src/f'{key}.npz', allow_pickle=False) as raw:
        state = raw['state'][:, ::2].copy()
        force = _average(raw['force'])
        # One scene flag per 60 Hz interval, independent of the number of
        # colliding bodies or duplicate reciprocal contact reports.
        pair = (raw['pair'] > .001).reshape(worlds, seconds*60, 2, n, n).any((2, 3, 4))
        ids = raw['ids']
        z = identify(free_sensor(raw['probe_state'], raw['probe_force']), weights, n)
    return dict(state=state, force=force, pair=pair, ids=ids, z=z.astype('f'))


def pack(src, dest, keys=KEYS):
    keys = tuple(keys)
    if not keys or len(set(keys)) != len(keys) or not set(keys) <= set(SUPPORTED):
        raise ValueError('Expected distinct training/validation split names')
    src, dest = Path(src), Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    weights = load_weights(WEIGHTS)
    meta = dict(hz=60, raw_hz=120, encoder_sha256=_digest(WEIGHTS),
                state='World-frame XYZ, XYZW, linear velocity and angular velocity, including t=0.',
                force='Average of two adjacent 120 Hz command samples in N.',
                pair='Any object pair above 0.001 N s in either 120 Hz tick.',
                z='Eight-dimensional frozen V21 free_id output from the one-second probe only.',
                splits={})
    for key in keys:
        checked = validate(src, key)
        data = _source(src, key, weights)
        shards = []
        for name, start, stop in _chunks(key):
            path = dest/name
            np.savez_compressed(path, **{k: v[start:stop] for k, v in data.items()})
            size = path.stat().st_size
            if size > MAX_BYTES:
                raise ValueError(f'Oversized shard {name}')
            shards.append(dict(file=name, start=start, stop=stop, sha256=_digest(path), bytes=size))
            print(name, size, flush=True)
        meta['splits'][key] = dict(source_sha256=checked['sha256'], worlds=len(data['ids']), shards=shards)
        del data
    (dest/'manifest.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n',
                                      encoding='utf8', newline='\n')


def load(src, key):
    """Read in protocol order. No SDK, GPU or raw recordings are needed."""
    if key not in SUPPORTED:
        raise ValueError(key)
    src = Path(src)
    meta = json.loads((src/'manifest.json').read_text(encoding='utf8'))
    if (meta['hz'], meta['raw_hz'], meta['encoder_sha256']) != (60, 120, _digest(WEIGHTS)):
        raise ValueError('Unexpected sampling or encoder')
    worlds, n, seconds, _ = SPLITS[key]
    ticks = 60*seconds
    spec = dict(state=((ticks+1, n, 13), 'f'), force=((ticks, n, 3), 'f'),
                pair=((ticks,), '?'), ids=((n,), np.int32), z=((n, 8), 'f'))
    result = {k: np.empty((worlds, *shape), dtype) for k, (shape, dtype) in spec.items()}
    split = meta['splits'][key]
    chunks = list(_chunks(key))
    if split['worlds'] != worlds or len(split['shards']) != len(chunks):
        raise ValueError('Incomplete split')
    for item, (name, start, stop) in zip(split['shards'], chunks):
        path = src/name
        if ((item['file'], item['start'], item['stop']) != (name, start, stop)
                or path.stat().st_size != item['bytes'] or item['bytes'] > MAX_BYTES
                or _digest(path) != item['sha256']):
            raise ValueError(f'Incorrect order or digest for {name}')
        with np.load(path, allow_pickle=False) as data:
            if sorted(data.files) != sorted(result):
                raise ValueError(f'Unexpected columns in {name}')
            for k, dest in result.items():
                x = data[k]
                if x.shape != dest[start:stop].shape or x.dtype != dest.dtype or not np.isfinite(x).all():
                    raise ValueError(f'Invalid {k} in {name}')
                dest[start:stop] = x
    protocol = make(key)
    np.testing.assert_array_equal(result['ids'], protocol['ids'])
    np.testing.assert_array_equal(result['force'], _average(protocol['force']))
    np.testing.assert_allclose(result['state'][:, 0], protocol['state0'], atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(result['state'][..., 3:7], axis=-1), 1., atol=1.1e-4)
    return result


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('src', type=Path)
    cli.add_argument('dest', type=Path)
    cli.add_argument('--keys', nargs='+', choices=SUPPORTED, default=KEYS,
                     help='Splits to package (default r23train r23val)')
    args = cli.parse_args()
    pack(args.src, args.dest, args.keys)
