"""Build an offline replay of the Franka launch and six archived test worlds.

python tools/visual_replay.py reference/visual reference/visual/replay.html
"""
import argparse
import json
from pathlib import Path

import numpy as np


TEMPLATE = Path(__file__).resolve().parents[1] / "docs/visual.template.html"


def load_cases(path, count):
    """Export measured poses, predicted poses and one impulse per unordered pair."""
    pose = (121, 4, 6)
    shapes = dict(state=pose, prior=pose, open_loop=pose, corrected=pose,
                  vision=(121, 4, 4), attrs=(4, 6), contact=(120, 4, 4))
    rows = [{} for _ in range(count)]
    with np.load(path, allow_pickle=False) as archive:
        batch = len(archive["state"])
        if batch < count:
            raise ValueError(f"{path}: expected at least {count} worlds")
        for key, shape in shapes.items():
            data = archive[key]
            if data.shape != (batch, *shape):
                raise ValueError(f"{path}: unexpected {key} shape {data.shape}")
            selected = data[:count].astype(float)
            if key == "vision":
                # Preserve missed detections as null, never JSON NaN or a
                # simulator fallback. Unsampled frames have no detections.
                for row, sequence in zip(rows, selected):
                    row[key] = [[p.round(9).tolist() if np.isfinite(p).all() and p[3] > 0
                                 else None for p in frame] for frame in sequence]
                continue
            if not np.isfinite(selected).all():
                raise ValueError(f"{path}: non-finite {key}")
            if key == "contact":
                if (selected < 0).any() or not np.array_equal(selected, selected.swapaxes(-1, -2)):
                    raise ValueError(f"{path}: invalid pair impulses")
                i, j = np.triu_indices(4, 1)
                selected = selected[:, :, i, j]
            elif key != "attrs":
                selected = selected[..., [0, 1, 4]]
            for row, sequence in zip(rows, selected):
                row[key] = sequence.round(9).tolist()
    return rows


def build(folder, output):
    cases = (load_cases(folder / "franka/predictions.npz", 1)
             + load_cases(folder / "test/predictions.npz", 6))
    payload = json.dumps(cases, allow_nan=False, separators=(",", ":"))
    template = TEMPLATE.read_text(encoding="utf-8")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(template.replace("__VISUAL_CASES__", payload), encoding="utf-8")
    print(f"{output} ({len(cases)} rollouts, {output.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory with franka and test prediction archives")
    parser.add_argument("output", type=Path, help="Standalone HTML destination")
    args = parser.parse_args()
    build(args.folder, args.output)
