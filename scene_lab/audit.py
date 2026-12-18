"""Audit public measurements, and optionally rerun the two-split reconstruction."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from .diagnostics import diagnostics
from .evaluate import match, objects, predict, score, summarize, voxelize, write
from .protocol import layout, names, COUNTS, NOVEL
from .results import results
from .surface import load_grid


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def equal(x, y, where="report"):
    if isinstance(x, dict):
        if not isinstance(y, dict) or x.keys() != y.keys():
            raise ValueError(f"Wrong fields at {where}")
        for key in x:
            equal(x[key], y[key], where+"."+key)
    elif isinstance(x, list):
        if not isinstance(y, list) or len(x) != len(y):
            raise ValueError(f"Wrong list at {where}")
        for i, (a, b) in enumerate(zip(x, y)):
            equal(a, b, f"{where}[{i}]")
    elif isinstance(x, float):
        np.testing.assert_allclose(x, y, atol=1e-8, rtol=1e-7, equal_nan=False, err_msg=where)
    elif x != y or type(x) is not type(y):
        raise ValueError(f"Wrong value at {where}")


def digest(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and p != root/"manifest.json"}


def audit(root, full=False, seal=False):
    root = Path(root)
    hashes = digest(root)
    if not seal:
        equal(hashes, read(root/"manifest.json")["sha256"])
    elif not full:
        raise ValueError("Seal only after a full reconstruction")
    if set(NOVEL["dev"]) & set(NOVEL["test"]):
        raise ValueError("Repeated additional shape family")
    for split in COUNTS:
        directory = root/split
        reports = []
        for index, name in enumerate(names(split)):
            folder = directory/name
            path = folder/"volumes.npz"
            one, multi, truth = [load_grid(path, k) for k in ("one", "multi", "truth")]
            original = read(folder/"oracle.json")
            specs = layout(split, index)
            equal(specs, [{k: v for k, v in x.items() if k != "parts"} for x in original])
            candidate = objects(multi)
            equal(candidate, read(folder/"objects.json"))
            record = read(folder/"metrics.json")
            equal(match(specs, candidate), record["assignment"])
            if full:
                predicted_one, predicted_multi, _ = predict(folder/"input.npz")
                np.testing.assert_array_equal(one, predicted_one)
                np.testing.assert_array_equal(multi, predicted_multi)
                computed, ref = score(folder, split, index, one, multi, candidate)
                np.testing.assert_array_equal(ref, truth)
                equal(computed, record)
            else:
                np.testing.assert_array_equal(voxelize(original)>0, truth)
                for key, volume in (("one", one), ("multi", multi)):
                    equal(float((volume & truth).sum()/(volume | truth).sum()), record[key]["volume_iou"])
            reports.append(record)
        summary = summarize(reports)
        equal(summary, read(directory/"summary.json"))
        if full:
            equal(diagnostics(directory, split), read(directory/"diagnostics.json"))
        actual = results(directory, split)
        equal(actual, read(directory/"function.json"))
        print(f"{split} · {len(reports)} scenes · volume IoU {summary['multi']['volume_iou']:.4f}"
              f" · paired tests {actual['fixtures']['summary']['paired_success']}"
              f" · raw mesh drops {actual['mesh_drop']['summary']['passed']}", flush=True)
    if full:
        from tools.scene_bundle import check_bundle
        check_bundle(root/"test", root/"meshes.zip", check=True)
    if seal:
        write(root/"manifest.json", {"sha256": hashes})
    print(f"Verified {len(hashes)} files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--seal", action="store_true")
    args = p.parse_args()
    audit(args.directory, args.full, args.seal)
