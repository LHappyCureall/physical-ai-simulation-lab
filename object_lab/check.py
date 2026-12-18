"""Validate a complete V17/V18 raw probe + rollout archive without starting Isaac Sim."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np

from pose_lab.geometry import FLOOR, HZ, PADDLE
from .protocol import SPLITS, make


# The collector uses this threshold when counting worlds with contact.
IMPULSE_NS = 1.e-5


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _contacts(pair, push):
    """Count active unordered pair-ticks once, regardless of reciprocal reports."""
    _require(np.min(pair) >= 0 and np.min(push) >= 0, 'Negative normal impulse')
    _require(not np.any(pair.diagonal(axis1=-2, axis2=-1)), 'Self-contact impulse')
    _require(np.array_equal(pair, pair.swapaxes(-1, -2)), 'Asymmetric object contact')
    i, j = np.triu_indices(pair.shape[-1], 1)
    active = pair[:, :, i, j] > IMPULSE_NS
    pushed = push > IMPULSE_NS
    starts = np.count_nonzero(active[:, 0])+np.count_nonzero(active[:, 1:] & ~active[:, :-1])
    return dict(pair_worlds=int(active.any((1, 2)).sum()), pushed_worlds=int(pushed.any((1, 2)).sum()),
                pair_ticks=int(np.count_nonzero(active)), pair_starts=int(starts),
                simultaneous_ticks=int(np.count_nonzero(active.sum(-1) >= 2)),
                push_ticks=int(np.count_nonzero(pushed)))


def _flight(state, force, mass, pair, push):
    # All catalog shapes fit inside an 80 mm sphere about their COM. Only
    # test free flight away from table and walls, with no pair/tool impulse.
    xyz = state[..., :3]
    clear = (xyz[..., 2] > FLOOR+.082) & (np.abs(xyz[..., :2]).max(-1) < .295)
    free = clear[:, :-1] & clear[:, 1:] & ~pair.any(-1) & (push == 0)
    w, t, j = np.nonzero(free)
    if len(w):
        dv = force[w, t, j]/mass[w, j, None]/HZ
        dv[:, 2] -= 9.81/HZ
        predicted = (state[w, t, j, 7:10]+dv)*(1.-.05/HZ)
        _require(np.allclose(predicted, state[w, t+1, j, 7:10], atol=2e-5, rtol=1e-5),
                 'Velocity inconsistent with free-flight force, mass, gravity or damping')
    return len(w)


def _episode(z, inputs, prefix, info):
    initial = inputs['probe0' if prefix else 'state0']
    force, paddle = inputs[prefix+'force'], inputs[prefix+'paddle']
    w, ticks, n, _ = force.shape

    def read(name, shape):
        field = prefix+name
        values = z[field]
        _require(values.shape == shape and values.dtype == np.float32 and np.isfinite(values).all(),
                 f'Invalid {field}, expected finite float32 {shape}')
        return values

    state = read('state', (w, ticks+1, n, 13))
    tcp = read('tcp', (w, ticks+1, 3))
    pair = read('pair', (w, ticks, n, n))
    push = read('push', (w, ticks, n))
    _require(np.allclose(state[:, 0], initial, atol=1.e-4, rtol=1.e-5), f'Incorrect {prefix}initial state')
    _require(np.max(np.abs(tcp-paddle)) <= 1.e-4, f'Incorrect {prefix}paddle tracking')
    stats = _contacts(pair, push)
    for name in ('pair_worlds', 'pushed_worlds'):
        _require(stats[name] == info.get(name), f'{prefix}{name} disagrees with manifest')
    stats['free_flight_steps'] = 0
    stats['ticks'] = ticks
    # Limit scratch memory for the training archives. Never remove quiet worlds.
    for start in range(0, w, 48):
        sl = slice(start, start+48)
        s = state[sl]
        q = s[..., 3:7]
        _require(np.max(np.abs(np.linalg.norm(q, axis=-1)-1.)) < 1.1e-4, 'Non-unit quaternion')
        _require(np.all((q[:, 1:]*q[:, :-1]).sum(-1) >= 0), 'Discontinuous quaternion branch')
        _require(np.max(np.abs(s[..., :2])) <= (.5 if info['walls'] else .9)
                 and s[..., 2].min() >= FLOOR-.01, 'Object outside arena')
        if info['walls']:
            _require(not np.any(push[sl]), 'Stationary remote paddle unexpectedly in contact')
            stats['free_flight_steps'] += _flight(
                s, force[sl], inputs['props'][sl, :, 0], pair[sl], push[sl])
    return stats


def validate(src, key, *, reidentified=None):
    """Check manifest and protocol, then return JSON-ready rollout and probe counts."""
    if key not in SPLITS:
        raise ValueError(f'Unknown split {key}')
    src = Path(src)
    path = src/f'{key}.npz'
    meta = json.loads((src/'manifest.json').read_text(encoding='utf8'))
    info = meta['files'][path.name]
    w, n, seconds, _ = SPLITS[key]
    _require(meta.get('smoke') is False, 'Smoke recordings cannot be evaluated as complete splits')
    _require(meta.get('physics_hz') == HZ and meta.get('floor_z_m') == FLOOR
             and meta.get('gravity_m_s2') == 9.81 and meta.get('paddle_size_m') == list(PADDLE)
             and meta.get('solver') == 'TGS' and meta.get('device') == 'cpu', 'Unexpected physics settings')
    expected = dict(worlds=w, objects=n, ticks=seconds*HZ, probe_ticks=HZ, walls=not key.startswith('arm'))
    _require(all(info.get(k) == v for k, v in expected.items()), f'Incorrect {key} metadata')
    _require(path.stat().st_size == info.get('bytes'), f'Incorrect size for {path.name}')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    _require(digest == info.get('sha256'), f'SHA-256 mismatch for {path.name}')

    inputs = make(key)
    provenance = None
    if reidentified is not None:
        from spatial_lab.engine import estimate
        inputs['props'], provenance = estimate(reidentified, key)
        _require(info.get('reidentified') == provenance, 'Probe or encoder provenance mismatch')
    else:
        _require('reidentified' not in info, 'Provide the source probes for reidentified data')
    outputs = {p+k for p in ('', 'probe_') for k in ('state', 'pair', 'push', 'tcp')}
    with np.load(path, allow_pickle=False) as z:
        _require(sorted(z.files) == sorted(set(inputs) | outputs), f'Unexpected arrays in {path.name}')
        for name, expected_values in inputs.items():
            recorded = z[name]
            correct = recorded.shape == expected_values.shape and recorded.dtype == expected_values.dtype
            if reidentified is not None and name == 'props':
                # Only the small neural encoder can differ across NumPy/BLAS builds.
                correct = correct and np.allclose(recorded, expected_values, rtol=0., atol=2.e-6)
                inputs['props'] = recorded  # check the dynamics with the actual simulated values
            else:
                correct = correct and np.array_equal(recorded, expected_values)
            _require(correct, f'Protocol mismatch for {key}/{name}')
        probe = _episode(z, inputs, 'probe_', dict(info['probe'], walls=info['walls']))
        main = _episode(z, inputs, '', info)
    report = dict(split=key, sha256=digest, worlds=w, objects=n, shapes=int(np.unique(inputs['ids']).size),
                  physics_hz=HZ, impulse_threshold_Ns=IMPULSE_NS, probe=probe, **main)
    if provenance is not None:
        report['reidentified'] = provenance
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('keys', nargs='+', choices=SPLITS)
    parser.add_argument('--reidentified', type=Path, help='Source directory containing measured probes')
    args = parser.parse_args()
    print(json.dumps([validate(args.src, key, reidentified=args.reidentified) for key in args.keys], indent=2, allow_nan=False))
