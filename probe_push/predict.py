"""Estimate mass, friction and the next pulse from 18 relative positions in mm."""
import argparse
import json
from pathlib import Path

import numpy as np

from .control import identify, plan
from .experiment import sha
from .followup import mismatch
from .network import predict


def recommend(model_dir, x_mm, target_mm):
    samples = np.asarray(x_mm, dtype=float)
    if samples.shape != (18,) or not np.isfinite(samples).all():
        raise ValueError("Supply 18 finite X displacements in millimetres, excluding t=0")
    if not 180 <= target_mm <= 550:
        raise ValueError("Choose a simulated target in the 180 to 550 mm range")
    lock = json.loads((model_dir / "second_freeze.json").read_text())
    model_file = model_dir / "model.npz"
    if sha(model_file) != lock["sha256"]["model.npz"]:
        raise ValueError("Checkpoint hash mismatch")
    x = samples[None, :] / 1000
    with np.load(model_file, allow_pickle=False) as weights:
        estimate = predict(weights, x)
    residual = float(mismatch(estimate, x)[0])
    routed = residual > lock["cutoff_m"]
    if routed:
        estimate = identify(x)
    return {
        "method": "fit" if routed else "mlp",
        "probe_rmse_mm": residual * 1000,
        "cutoff_mm": lock["cutoff_m"] * 1000,
        "mass_kg": float(estimate[0, 0]),
        "mu": float(estimate[0, 1]),
        "target_mm": target_mm,
        "simulated_pulse_N": float(plan(estimate, target_mm / 1000)[0]),
        "duration_ms": 50,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="A JSON array of 18 X displacements in mm")
    parser.add_argument("--target-mm", type=float, default=350)
    parser.add_argument("--model-dir", type=Path, default=Path("reference"))
    args = parser.parse_args()
    sample = json.loads(args.samples.read_text(encoding="utf8"))
    print(json.dumps(recommend(args.model_dir, sample, args.target_mm), indent=2))
