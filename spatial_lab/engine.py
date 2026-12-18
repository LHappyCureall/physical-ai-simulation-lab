"""Frozen V21 system identification and CPU PhysX replay audit."""
from argparse import ArgumentParser
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from object_lab.model import CENTER, WIDTH, free_sensor, identify
from object_lab.protocol import SPLITS


CHECKPOINT = Path(__file__).resolve().parents[1]/'reference/spatial/model/weights.npz'
KEYS = ('s21five', 's21eight')


def estimate(src, key):
    """Read only probe measurements and commands. No rollout or property labels."""
    if key not in (*KEYS, 's21val'):
        raise ValueError('Expected a V21 free-motion split')
    with np.load(Path(src)/f'{key}.npz', allow_pickle=False) as recorded:
        probe = recorded['probe_state']
        force = recorded['probe_force']
    w, n = SPLITS[key][:2]
    if (probe.shape != (w, 121, n, 13) or force.shape != (w, 120, n, 3)
            or not np.isfinite(probe).all() or not np.isfinite(force).all()):
        raise ValueError(f'Incomplete probe for {key}')
    raw = CHECKPOINT.read_bytes()
    with np.load(BytesIO(raw), allow_pickle=False) as weights:
        features = free_sensor(probe, force)
        z = identify(features, weights, n)
    if z.shape != (w, n, 8) or not np.isfinite(z).all():
        raise ValueError('Invalid learned probe code')
    props = (CENTER+WIDTH*np.clip(z[..., :2], -1., 1.)).astype('f')
    provenance = dict(encoder='V21 free_id', model_sha256=hashlib.sha256(raw).hexdigest(),
                      probe_state_sha256=hashlib.sha256(probe.tobytes()).hexdigest(),
                      probe_force_sha256=hashlib.sha256(force.tobytes()).hexdigest())
    return props, provenance


def _split(root, key):
    from object_lab.check import validate
    from pose_lab.score import window
    from unified_lab.shapes import catalog, offsets
    from .score import impacts, summarize

    source, replay = root/'data', root/'engine'
    checked = validate(replay, key, reidentified=source)
    with np.load(replay/f'{key}.npz', allow_pickle=False) as z:
        predicted = z['state'][:, 12::12, :, :7]
        estimates = z['props']
        ids = z['ids'][0]

    # Query poses and labels are opened for scoring only after the independent
    # replay has passed its probe-only provenance and protocol checks.
    reference = validate(source, key)
    with np.load(source/f'{key}.npz', allow_pickle=False) as z:
        truth = z['state'][:, 12::12, :, :7]
        pairs = z['pair']
        error = np.abs(estimates-z['props'])
    layout = tuple(offsets(catalog()[i]) for i in ids)
    result = summarize(predicted, truth, layout, window(pairs), window(pairs, True), impacts(pairs), False)
    result['six_second_mm'] = np.linalg.norm(
        predicted[..., :3]-truth[..., :3], axis=-1).mean((0, 2)).reshape(-1, 60).mean(-1).astype(float)*1000.
    result['six_second_mm'] = result['six_second_mm'].tolist()
    result['capture'] = checked
    result['reference_sha256'] = reference['sha256']
    result['property_mae'] = dict(mass_g=float(error[..., 0].mean()*1000), friction=float(error[..., 1].mean()))
    return result


def evaluate(root):
    """Score 10 Hz engine trajectories with impact windows from the reference."""
    return {key: _split(Path(root), key) for key in KEYS}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(evaluate(parser.parse_args().root), indent=2, allow_nan=False))
