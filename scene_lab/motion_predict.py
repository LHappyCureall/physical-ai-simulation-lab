"""Blind V11 estimator. Accepts only RGB-D frames and calibration, no simulator state."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

from .motion_vision import detect
from .motion_fit import fit
from .motion_protocol import HZ, MASS, SNAPS, THICKNESS, force, rotation


def forward(model, rest, mass):
    """Predict marker paths during the known COM pull, with semi-implicit steps."""
    f = np.array(force(0, True)[:2])
    if model["kind"] == "slide":
        u = np.asarray(model["axis"])
        t = np.asarray(SNAPS)
        distance = (u @ f) * t * (t+1) / (2*mass*HZ**2)
        return rest + distance[:, None, None]*u
    pivot = np.asarray(model["pivot"])
    arm = model["center"] - pivot
    inertia = mass*((model["width"]**2 + THICKNESS**2)/12 + arm @ arm)
    angle, omega, out = 0., 0., [rest]
    for step in range(1, SNAPS[-1]+1):
        r = rotation(angle) @ arm
        omega += (r[0]*f[1]-r[1]*f[0])/(HZ*inertia)
        angle += omega/HZ
        if step in SNAPS:
            out.append((rest-pivot) @ rotation(angle).T + pivot)
    return np.array(out)


def identify(model, points):
    valid = np.isfinite(points).all(axis=(1, 2))
    if not valid[0] or valid.sum() < 3:
        return MASS, True

    def loss(mass):
        delta = forward(model, points[0], mass)[valid] - points[valid]
        return float(np.sum(delta**2))

    result = minimize_scalar(loss, bounds=(.35, 2.5), method="bounded")
    return (float(result.x), False) if result.success else (MASS, True)


def estimate(points):
    """Short and active use disjoint cutoffs on the same recorded pull."""
    fixed = fit(points[:1])
    # Width, pose and centre come only from the initial frame. Falling back
    # ensures that even complete tracking failure has a measurable cost.
    if fixed["center"] is None:
        fixed.update(center=[0., 0.], yaw=0., width=.39)
    fixed.update(kind="slide", axis=[0., -1.], reason="front-facing slide prior")
    result = {"static": dict(model=fixed, fallback=False)}
    for key, stop in (("short", 3), ("active", 5)):
        candidate = fit(points[:stop])
        fallback = candidate["kind"] == "unknown"
        result[key] = dict(model=fixed if fallback else candidate,
                           fallback=fallback, reason=candidate["reason"])
    mass, prior = (MASS, True) if fallback else identify(candidate, points)
    result["identified"] = dict(model=dict(result["active"]["model"], mass=mass),
                                fallback=fallback, mass_prior=prior)
    return result


def observe(path):
    with np.load(path, allow_pickle=False) as f:
        fields = set(f.files)
        rgb, depth, K, T = (f[k] for k in ("rgb", "depth", "K", "T"))
    if (fields != {"rgb", "depth", "K", "T"} or depth.dtype != np.uint16
            or depth.ndim != 3 or depth.shape[0] != 5 or rgb.shape != (*depth.shape, 3)):
        raise ValueError("Expected five aligned RGB-D frames and K, T")
    return np.array([detect(im, z.astype(float)/10000., K, T)
                     for im, z in zip(rgb, depth)])


def predict(source, dest):
    paths = sorted(source.glob("*.npz"))
    if not paths or [p.stem for p in paths] != [f"{i:03}" for i in range(len(paths))]:
        raise ValueError("Expected consecutive 000.npz, 001.npz, ...")
    tracks = np.array([observe(p) for p in paths])
    rows = [dict(id=p.stem, **estimate(x[..., :2])) for p, x in zip(paths, tracks)]
    dest.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(dest/"tracks.npz", xyz=tracks)
    (dest/"models.json").write_text(json.dumps(rows, indent=1, allow_nan=False)+"\n", newline="\n")
    print(len(rows), "panels,", np.isfinite(tracks).all(axis=-1).sum(), "tags detected")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    predict(args.inputs, args.out)
