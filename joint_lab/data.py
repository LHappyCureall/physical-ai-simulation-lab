"""Data contract. Split before branching, share one observed prefix across all plans."""
import hashlib
import json
import numpy as np
from .protocol import HORIZON, PREFIX, SPLITS, SEEDS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root, split):
    n, b = SPLITS[split]
    path = root/(split+".npz")
    meta = json.loads((root/"manifest.json").read_text())
    if meta["smoke"] or meta["files"][path.name]["sha256"] != digest(path):
        raise ValueError(f"Check full dataset and SHA-256 for {split}")
    with np.load(path) as f:
        x, a = f["xy"], f["actions"]
    if x.shape != (n, b, PREFIX+HORIZON+1, 2, 2) or a.shape != (n, b, PREFIX+HORIZON, 2):
        raise ValueError("Bad panel or action dimensions")
    if not np.isfinite(x).all() or not np.isfinite(a).all():
        raise ValueError("Non-finite observation")
    if np.max(np.abs(x[:, :, :5]-x[:, :1, :5])) > .0001 or not np.allclose(a[:, :, :4], [0., -3.6]):
        raise ValueError("Branches did not share a common probe")
    return x, a


def sensor(x, split, camera_tracks=None):
    if split == "camera":
        with np.load(camera_tracks) as f:
            pts = f["xyz"][..., :2].astype(np.float32)
        if pts.shape != (len(x), 5, 2, 2) or not np.isfinite(pts).all():
            raise ValueError("Invalid V11 camera file")
        return pts
    if split == "train":
        raise ValueError("Training noise must be freshly sampled")
    clean = x[:, 0, :5]
    noise = np.random.default_rng(1000+SEEDS[split]).normal(0., .0003, clean.shape)
    return (clean + noise).astype(np.float32)
