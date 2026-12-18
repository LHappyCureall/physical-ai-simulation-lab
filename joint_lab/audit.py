"""Validate V12 raw data, scorecards, branch selection, observations and frozen networks."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
from .bank import D
from .data import digest, load
from .evaluate import SPLITS, observed, compute
from .forecast import forecast
from .protocol import sample
from .score import METHODS


def compare(a, b):
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            raise ValueError("Mismatched score fields")
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            raise ValueError("Mismatched score lengths")
        for u, v in zip(a, b):
            compare(u, v)
    elif isinstance(a, float):
        if not np.isclose(a, b, rtol=1e-7, atol=1e-6):
            raise ValueError(f"Mismatch {a} vs {b}")
    elif a != b:
        raise ValueError("Incorrect choice, count or label")


def check(root, networks):
    for split in ("train", "val"):
        _, actions = load(root/"training", split)
        np.testing.assert_array_equal(actions, sample(split)[1])
    for model in ("gru", "evidence"):
        run = json.loads((root/"models"/(model+".json")).read_text())
        config = run["config"]
        if config["dataset"] != digest(root/"training"/"manifest.json"):
            raise ValueError("Training manifest mismatch")
        if min(run["history"], key=lambda r: r["val_mm"])["step"] != config["selected_step"]:
            raise ValueError("Checkpoint selection mismatch")
        with np.load(root/"models"/(model+".npz")) as f:
            if sum(f[k].size for k in f.files) != config["parameters"]:
                raise ValueError("Checkpoint parameter count mismatch")
            for k in f.files:
                if not np.isfinite(f[k]).all():
                    raise ValueError("Invalid model parameters")
    for split in SPLITS:
        probe, plans = observed(root, split)
        with np.load(root/split/"predictions.npz") as f:
            pred = {k: f[k] for k in METHODS}
            weights = f["weights"]
        if weights.shape != (len(probe), D) or np.any(weights < 0):
            raise ValueError("Invalid mixture weights")
        np.testing.assert_allclose(weights.sum(1), 1., atol=1e-6)
        report, truth, goal = compute(root, split, pred)
        compare(report, json.loads((root/split/"scores.json").read_text()))
        if networks:
            regenerated, w = forecast(root/"models", probe, plans)
            np.testing.assert_allclose(w, weights, atol=1e-5, rtol=1e-5)
            for k in pred:
                np.testing.assert_allclose(regenerated[k], pred[k], atol=2e-5, rtol=1e-5)
        if split == "camera":
            with np.load(root/"viewer.npz") as f:
                for k, v in dict(truth=truth, actions=plans[:, :, 4:], goal=goal, probe=probe,
                                 learned=pred["learned"], v11=pred["v11"],
                                 labels=[r["mechanism"] for r in report["panels"]]).items():
                    np.testing.assert_array_equal(f[k], v)
        print(split, report["worlds"], "panels,", report["candidates"], "candidates verified")
    print("Recomputed trained networks" if networks else "Archived predictions only")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--networks", action="store_true", help="Require PyTorch")
    args = ap.parse_args()
    check(args.root, args.networks or importlib.util.find_spec("torch") is not None)
