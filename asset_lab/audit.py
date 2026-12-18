"""Audit saved asset experiments without a simulator, PyTorch or network access."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import canopy, drop, pepper, player


SCENES = {"canopy": canopy, "player": player, "pepper": pepper}
TIME = np.arange(121)/30


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _vector(data, length, key):
    x = np.asarray(data)
    _require(x.dtype.kind in "iuf" and x.shape == (length,) and np.isfinite(x).all(),
             f"Invalid numeric channel {key}")
    return x


def _trace(name, data):
    _require(data["asset"] == name and data["physics_hz"] == 120 and data["fps"] == 30
             and data["resolution"] == [1280, 720] and data["render_passes"] >= 1,
             f"Invalid {name} capture metadata")
    t = _vector(data["time"], len(TIME), "time")
    _require(np.allclose(t, TIME, atol=1e-9, rtol=0), f"Invalid {name} time grid")
    values = {k: _vector(x, len(t), k) for k, x in data["samples"].items()}
    if name == "player":
        lid, rpm, arm = np.array([player.command(s) for s in t]).T
        for key, expected in (("lid_target", -lid), ("arm_target", -arm), ("rpm_target", -rpm/6)):
            np.testing.assert_allclose(values[key], expected, atol=1e-8)
    elif name == "canopy":
        np.testing.assert_allclose(values["probe_z_m"], [canopy.probe(s)[2] for s in t], atol=1e-8)
    metrics = SCENES[name].validate(values)
    _require(metrics.keys() == data["metrics"].keys(), f"Unexpected metrics for {name}")
    for key, v in metrics.items():
        np.testing.assert_allclose(v, data["metrics"][key], rtol=1e-9, atol=1e-10,
                                   equal_nan=False, err_msg=f"{name}.{key}")
    return metrics


def _mesh(parts):
    visible, colliders, triangles = 0, 0, 0
    for part in parts:
        name = part["name"]
        _require(isinstance(name, str) and name and isinstance(part["hidden"], bool)
                 and isinstance(part["collider"], bool), "Invalid part metadata")
        color = _vector(part["color"], 3, name)
        _require(((0 <= color) & (color <= 1)).all(), f"Invalid colour for {name}")
        v = _vector(part["vertices"], len(part["vertices"]), name).reshape(-1, 3)
        f = np.asarray(part["indices"])
        _require(f.ndim == 1 and f.size and f.size % 3 == 0 and f.dtype.kind in "iu"
                 and f.min() >= 0 and f.max() < len(v), f"Invalid indices for {name}")
        a, b, c = v[f.reshape(-1, 3)].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
        # A visual UV surface may have collapsed triangles at its poles.
        _require(np.isfinite(area).all() and area.max() > 0
                 and (not part["collider"] or area.min() > 0), f"Collapsed surface for {name}")
        triangles += len(area)
        visible += not part["hidden"]
        colliders += part["collider"]
    _require(visible and colliders, "Expected both visual and collision geometry")
    return dict(visible=visible, colliders=colliders, triangles=triangles)


def _media(folder):
    with Image.open(folder/"still.jpg") as im:
        _require(im.format == "JPEG" and im.size == (1280, 720), f"Invalid still in {folder}")
        im.load()
    # Check MP4 container structure without a video decoder.
    raw = (folder/"demo.mp4").read_bytes()
    offset, boxes = 0, set()
    while offset < len(raw):
        size = int.from_bytes(raw[offset:offset+4], "big")
        kind = raw[offset+4:offset+8]
        _require(8 <= size <= len(raw)-offset, f"Truncated MP4 in {folder}")
        if size > 8:
            boxes.add(kind)
        offset += size
    _require({b"ftyp", b"moov", b"mdat"} <= boxes, f"Missing MP4 sections in {folder}")


def _hashes(root):
    # The HTML viewer is generated separately.
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for folder in (*SCENES, "catalog", "failures")
            for path in sorted((root/folder).rglob("*")) if path.is_file()}


def audit(root, seal=False):
    root = Path(root)
    manifest = root/"manifest.json"
    files = _hashes(root)
    if not seal:
        stored = _read(manifest)["sha256"]
        changed = sorted(k for k in files.keys() | stored.keys() if files.get(k) != stored.get(k))
        _require(not changed, f"Asset manifest mismatch {changed}")
    results = {}
    for name in SCENES:
        folder = root/name
        metrics = _trace(name, _read(folder/"trace.json"))
        results[name] = dict(metrics=metrics, mesh=_mesh(_read(folder/"mesh.json")))
        _media(folder)
    # Check inclusion and shape. The optional slide --check command refits the model.
    slide = _read(root/"pepper"/"sliding.json")
    _vector(slide["prediction_x_m"], len(TIME), "prediction_x_m")
    results["catalog"] = drop.audit(root/"catalog")
    if seal:
        manifest.write_text(json.dumps({"sha256": files}, indent=2, sort_keys=True)+"\n",
                            encoding="utf-8", newline="\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seal", action="store_true",
                        help="Write the SHA-256 manifest after successful semantic checks")
    opts = parser.parse_args()
    for scene, result in audit(opts.directory, opts.seal).items():
        print(scene, result.get("metrics", "verified"))
