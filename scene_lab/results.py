"""Score physical trials from recorded poses, keeping missing attempts in the denominator."""
import argparse
import json
from pathlib import Path
import numpy as np

from . import hinges, implements, mesh_probe
from .physics import dimensions
from .protocol import HZ, STEPS, KINDS, VARIANTS, names, layout


def _trajectory(root, split, filename):
    with np.load(root/filename, allow_pickle=False) as d:
        data = dict(d)
    np.testing.assert_array_equal(data["scenes"], names(split))
    np.testing.assert_allclose(data["t"], np.arange(STEPS+1)/HZ, atol=1e-10, rtol=0)
    return data


def probes(root, split):
    root = Path(root)
    sizes, valid = dimensions(root, split)
    origins = names(split)
    d = _trajectory(root, split, "traces.npz")
    np.testing.assert_array_equal(d["variants"], VARIANTS)
    np.testing.assert_array_equal(d["kinds"], KINDS)
    np.testing.assert_array_equal(d["valid"], valid)
    np.testing.assert_allclose(d["sizes"], sizes, rtol=0, atol=1e-8)
    pose = d["pose"]
    if pose.shape != (*valid.shape, STEPS+1, 7) or not np.isfinite(pose).all() or pose[~valid].any():
        raise ValueError("Invalid pose tensor or non-empty skipped fixture")
    counts = {kind: dict.fromkeys(VARIANTS, 0) for kind in KINDS}
    pairs, details = dict.fromkeys(KINDS, 0), {}
    for i, name in enumerate(origins):
        details[name] = {}
        for k, kind in enumerate(KINDS):
            scores = {}
            grader = hinges.score if k < 2 else implements.score
            for j, branch in enumerate(VARIANTS):
                outcome = dict(passed=False, stages=0, missing=True)
                if valid[i, k, j]:
                    outcome = grader(kind, sizes[i, k, j], pose[i, k, j])
                scores[branch] = outcome
                counts[kind][branch] += int(outcome["passed"])
            pairs[kind] += int(scores["reference"]["passed"] and scores["reconstructed"]["passed"]
                               and valid[i, k, 2] and not scores["fault"]["passed"])
            details[name][kind] = scores
    totals = {key: sum(row[key] for row in counts.values()) for key in VARIANTS}
    summary = dict(per_kind=len(origins), per_variant=len(origins)*len(KINDS), total=len(origins)*12,
                   passed=counts, passes=totals, discriminated=pairs, paired_success=sum(pairs.values()),
                   missing=int((~valid).sum()))
    return dict(summary=summary, scenes=details)


def meshes(root, split):
    data = _trajectory(Path(root), split, "mesh.npz")
    modes = mesh_probe.MODES
    np.testing.assert_array_equal(data["modes"], modes)
    expected = (len(names(split)), len(modes))
    if (data["pose"].shape != (*expected, STEPS+1, 7) or
            data["triangles"].shape != expected or (data["triangles"] < 0).any()):
        raise ValueError("Expected a physical trace for every mesh")
    counts, details = dict.fromkeys(modes, 0), {}
    for i, name in enumerate(names(split)):
        task = layout(split, i)[2]
        details[name] = {}
        for j, mode in enumerate(modes):
            outcome = mesh_probe.score(task, data["pose"][i, j])
            outcome["triangles"] = int(data["triangles"][i, j])
            counts[mode] += int(outcome["passed"])
            details[name][mode] = outcome
    return dict(summary=dict(per_mode=expected[0], passed=counts), scenes=details)


def results(root, split):
    return dict(fixtures=probes(root, split), mesh_drop=meshes(root, split))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=["dev", "test"])
    args = p.parse_args()
    data = results(args.root, args.split)
    (args.root/"function.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",
                                           encoding="utf8", newline="\n")
    for key, val in data.items():
        print(key, val["summary"])
