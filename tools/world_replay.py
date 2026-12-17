"""Embed the first four held-out rollouts per object count in an offline viewer.

python tools/world_replay.py reference/world reference/world/replay.html
"""
import argparse
import json
from pathlib import Path

import numpy as np


TEMPLATE = Path(__file__).resolve().parents[1] / "docs/world.template.html"
CASES = 4


def read_archive(folder, n):
    path = folder / f"replay_{n}.npz"
    state_shape = (181, n, 4)
    shapes = dict(state=state_shape, predicted=state_shape, baseline=state_shape,
                  attrs=(n, 2), action=(180, n, 2))
    cases = [{} for _ in range(CASES)]
    with np.load(path, allow_pickle=False) as archive:
        batch = None
        for key, shape in shapes.items():
            values = archive[key]
            if batch is None:
                batch = len(values)
            if batch < CASES or values.shape != (batch, *shape):
                raise ValueError(f"{path}: expected {key}[B,{shape}], B >= {CASES}, "
                                 f"got {values.shape}")
            selected = values[:CASES].astype(float)
            if not np.isfinite(selected).all():
                raise ValueError(f"{path}: non-finite sample in {key}")
            if key == "attrs" and (selected <= 0).any():
                raise ValueError(f"{path}: mass and radius must be positive")
            for case, array in zip(cases, selected):
                case[key] = array.round(9).tolist()
    return cases


def build(folder, output):
    data = {n: read_archive(folder, n) for n in (4, 6, 8)}
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    template = TEMPLATE.read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__WORLD_REPLAY__", payload), encoding="utf-8")
    print(f"{output} ({len(data)*CASES} rollouts, {output.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory with replay_4, replay_6 and replay_8 NPZ files")
    parser.add_argument("output", type=Path, help="Standalone HTML file")
    args = parser.parse_args()
    build(args.folder, args.output)
