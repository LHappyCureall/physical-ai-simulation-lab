"""Post-hoc camera subsets, local occupancy and matched fixture extent errors.

Only the two additional camera subsets are carved. The primary baseline,
seven-view volume and reference come from the saved experiment. Reference
centres and identities are used for diagnostics after reconstruction.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import frames, match, write
from .fusion import carve
from .protocol import KINDS, ORIGIN, PITCH, SHAPE, layout, names
from .surface import load_grid


SETS = {"one": [0], "overhead": [1], "oblique6": [0, 2, 3, 4, 5, 6],
        "multi": list(range(7))}


def iou(predicted, truth):
    union = np.count_nonzero(predicted | truth)
    if not union:
        raise ValueError("Unexpected empty reference region")
    return np.count_nonzero(predicted & truth)/union


def local_iou(predicted, truth, objects):
    """Partition all cells, including false positives, by nearest XY centre."""
    x, y = [a + PITCH*(np.arange(n)+.5) for a, n in zip(ORIGIN[:2], SHAPE[:2])]
    distances = [(x[:, None]-o["xy"][0])**2 + (y[None, :]-o["xy"][1])**2 for o in objects]
    region = np.argmin(distances, axis=0)
    return {obj["kind"]: iou(predicted[region == i], truth[region == i])
            for i, obj in enumerate(objects)}


def _extent(errors):
    result = {"matched": len(errors)}
    for key in ("raw", "corrected"):
        xyz = np.asarray([v[key] for v in errors])
        result[key] = float(xyz.mean()) if len(errors) else None
        result[key+"_xyz"] = xyz.mean(axis=0).tolist() if len(errors) else None
    return result


def _scene(folder, specs):
    inputs = frames(folder/"input.npz", 7)
    volume = folder/"volumes.npz"
    truth = load_grid(volume, "truth")
    multi = load_grid(volume, "multi")
    scores = {"one": iou(load_grid(volume, "one"), truth), "multi": iou(multi, truth)}
    for mode in ("overhead", "oblique6"):
        grid = carve([inputs[j] for j in SETS[mode]], ORIGIN, SHAPE, PITCH)
        scores[mode] = iou(grid, truth)

    # Nominal fixture dimensions are known only to this scorer. The extra
    # shapes have different envelope conventions and are excluded here.
    detections = json.loads((folder/"objects.json").read_text(encoding="utf-8"))
    metrics = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
    for mode in ("one", "multi"):
        np.testing.assert_allclose(scores[mode], metrics[mode]["volume_iou"], atol=1e-12, rtol=0)
    assignment = match(specs, detections)
    if assignment != metrics["assignment"]:
        raise ValueError(f"Changed instance matching for {folder.name}")
    errors = {}
    for obj, idx in zip(specs, assignment):
        if obj["kind"] in KINDS and idx is not None:
            errors[obj["kind"]] = {
                key: (1000*np.abs(np.subtract(detections[idx][field], obj["size"]))).tolist()
                for key, field in (("raw", "raw_size"), ("corrected", "size"))}
    return dict(volume_iou={key: scores[key] for key in SETS},
                kind_iou=local_iou(multi, truth, specs),
                fixture_extent_mm=_extent(list(errors.values())), fixture_errors_mm=errors)


def diagnostics(root, split):
    scenes = {}
    for i, name in enumerate(names(split)):
        scenes[name] = _scene(root/name, layout(split, i))
    groups = {}
    errors = []
    for scene in scenes.values():
        for key, value in scene["kind_iou"].items():
            groups.setdefault(key, []).append(value)
        errors.extend(scene["fixture_errors_mm"].values())
    summary = dict(
        volume_iou={k: float(np.mean([s["volume_iou"][k] for s in scenes.values()])) for k in SETS},
        kind_iou={k: float(np.mean(group)) for k, group in groups.items()},
        kind_counts={k: len(group) for k, group in groups.items()},
        fixture_extent_mm=_extent(errors))
    return dict(split=split, view_indices=SETS, summary=summary, scenes=scenes)


def _compare(actual, saved, path="diagnostics"):
    if isinstance(actual, dict):
        if not isinstance(saved, dict) or actual.keys() != saved.keys():
            raise ValueError(f"Changed fields at {path}")
        for key, value in actual.items():
            _compare(value, saved[key], path+"."+key)
    elif isinstance(actual, (float, list)):
        np.testing.assert_allclose(actual, saved, atol=1e-9, rtol=0, equal_nan=False, err_msg=path)
    elif actual != saved:
        raise ValueError(f"Mismatch at {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = diagnostics(args.root, args.split)
    path = args.root/"diagnostics.json"
    if args.check:
        _compare(result, json.loads(path.read_text(encoding="utf-8")))
    else:
        write(path, result)
    print(json.dumps(result["summary"], indent=2))
