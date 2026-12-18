"""Reconstruct, compare a withheld view and replay the containment checks offline."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bay import BRANCHES, HEIGHT, OFFSETS, REFERENCE, WIDTH, author
from .drop import _local
from .recover import fit


def require(ok, description):
    if not ok:
        raise ValueError(description)


def frame(path):
    with np.load(path, allow_pickle=False) as raw:
        arrays = dict(raw)
    require(arrays["rgb"].shape == (HEIGHT, WIDTH, 3) and arrays["rgb"].dtype == np.uint8
            and arrays["depth"].shape == (HEIGHT, WIDTH), "Unexpected camera frame")
    return arrays


def foreground(f):
    eye = f["T"][:3, 3]
    z = (f["T"][:3, :3] @ np.linalg.inv(f["K"]))[2]
    d = f["depth"]
    valid = np.isfinite(d) & (d > 0)
    dz = z[0]*(np.arange(WIDTH)+.5) + z[1]*(np.arange(HEIGHT)[:, None]+.5) + z[2]
    return valid & (eye[2]+dz*np.where(valid, d, 0) > .01)


def appearance(a, b):
    for key in ["K", "T"]:
        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-9)
    ma, mb = foreground(a), foreground(b)
    union, overlap = ma | mb, ma & mb
    require(overlap.sum() > 1000, "Missing foreground")
    pixels = np.abs(a["rgb"].astype(float)-b["rgb"])[union]
    return dict(foreground_iou=float(overlap.sum()/union.sum()), rgb_mae_255=float(pixels.mean()))


def physical(pose, height, width, depth):
    """One branch with axes (sample, body, xyzw pose)."""
    require(pose.shape == (361, 4, 7) and np.isfinite(pose).all(), "Invalid physics trace")
    np.testing.assert_allclose(np.linalg.norm(pose[:, :, 3:], axis=-1), 1., atol=2e-5)
    xyz = pose[:, :, :3]
    radius = .035
    rel = _local(xyz[:, 3] - xyz[:, 0], pose[:, 0, 3:])
    wall = min(.025, .055*min(width, depth, height))
    margin = np.array([width/2-wall, depth/2-2*wall]) - np.abs(rel[:, :2]) - radius
    inside = (margin.min(axis=1) > 0) & (rel[:, 2]+radius < height)
    inside &= rel[:, 2]-radius >= wall-.002
    require(rel[0, 2] > height+radius and np.ptp(rel[:, 2]) > .2, "Expected a falling ball")
    still = np.linalg.norm(xyz[:121, :3]-xyz[0, :3], axis=-1).max()
    slide = xyz[-1, 0, 0]-xyz[120, 0, 0]
    require(still < .003 and .025 < slide < .1, "Balance or horizontal response failed")
    require(np.max(np.linalg.norm(xyz[-60:]-xyz[-1], axis=-1)) < .002, "Scene did not settle")
    loaded = bool(inside[90:121].all())
    retained = bool(loaded and inside[121:].all())
    return dict(pre_push_drift_mm=float(still*1000), crate_travel_mm=float(slide*1000),
                load=loaded, retain=retained, completed_stages=int(loaded)+int(retained),
                final_ball_center_mm=float(rel[-1, 2]*1000))


def evaluate(root):
    inputs = [frame(root/f"fit{i}.npz") for i in range(2)]
    estimated = fit(inputs)
    saved = json.loads((root/"layout.json").read_text(encoding="utf8"))
    require(len(saved) == len(estimated) == 3, "Expected three objects")
    dims, centers = [], []
    for pred, stored, ref in zip(estimated, saved, REFERENCE):
        require(pred["kind"] == ref["kind"] == stored["kind"], "Wrong category")
        for k in ("width", "depth", "height", "x", "y"):
            require(abs(pred[k]-stored[k]) < 1e-8, "Stored layout differs from depth fit")
        dims.extend(abs(pred[k]-ref[k])*1000 for k in ("width", "depth", "height"))
        centers.append(float(1000*np.hypot(pred["x"]-ref["x"], pred["y"]-ref["y"])))
    with TemporaryDirectory() as tmp:
        for name, spec in (("source", REFERENCE), ("recovered", saved)):
            author(Path(tmp), name, spec)
        for usd in Path(tmp).glob("*.usda"):
            require(usd.read_bytes() == (root/usd.name).read_bytes(), f"USD mismatch {usd.name}")
    views = [frame(root/f"hold_{n}.npz") for n in BRANCHES]
    require(all(not np.allclose(f["T"], views[0]["T"]) for f in inputs), "Overlapping camera split")
    report = dict(extent_mae_mm=float(np.mean(dims)), extent_max_mm=max(dims),
                  xy_mean_mm=float(np.mean(centers)), xy_max_mm=max(centers))
    with np.load(root/"physics.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["name"], BRANCHES)
        np.testing.assert_allclose(data["offset"], OFFSETS)
        np.testing.assert_allclose(data["t"], np.arange(361)/120, atol=1e-10)
        p = data["pose"].astype(float)
    require(p.shape == (361, 3, 4, 7), "Expected three parallel experiments")
    p[..., 0] -= np.asarray(OFFSETS)[None, :, None]
    for i, name in enumerate(BRANCHES):
        layout = REFERENCE if not i else saved
        expected = [[a["x"], a["y"], 0] for a in layout] + [[-.22, -.18, .65]]
        np.testing.assert_allclose(p[0, i, :, :3], expected, rtol=0., atol=.004)
        c = layout[0]
        result = physical(p[:, i], c["height"], c["width"], c["depth"])
        require(result["completed_stages"] == (0 if i == 2 else 2), "Unexpected containment outcome")
        if i:
            result.update(appearance(views[0], views[i]))
        report[name] = result
    report["sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in sorted(root.iterdir()) if f.suffix in (".npz", ".usda")}
    return report


def audit(root, write=False):
    root = Path(root)
    actual = evaluate(root)
    path = root/"metrics.json"
    if write:
        path.write_text(json.dumps(actual, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    else:
        expected = json.loads(path.read_text(encoding="utf8"))

        def check(a, b):
            if isinstance(a, dict):
                require(a.keys() == b.keys(), "Metric keys differ")
                for key in a:
                    check(a[key], b[key])
            elif isinstance(a, float):
                np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-7, equal_nan=False)
            else:
                require(a == b, "Metric or file hash mismatch")

        check(actual, expected)
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true", help="Save a new metrics.json")
    opt = parser.parse_args()
    report = audit(opt.root, opt.write)
    report.pop("sha256")
    print(json.dumps(report, indent=2))
