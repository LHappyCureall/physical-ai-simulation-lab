"""Rescore every recorded world offline using NumPy.

Frame zero is the shared observation. ADE and geometric diagnostics use all
180 subsequent frames. FDE is the mean Euclidean center error at a specified
frame, preserving object identity. These checks establish archive consistency,
not the provenance of the simulator or model.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .physx import sample


HORIZONS = (1, 15, 30, 90, 180)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _validate(data, n):
    _require({"state", "attrs", "action", "predicted", "baseline"} <= set(data),
             "Missing required replay arrays")
    state, attrs, action = data["state"], data["attrs"], data["action"]
    _require(state.ndim == 4 and state.shape[1:] == (181, n, 4), "Invalid state shape")
    b = len(state)
    _require(b >= 64, "Expected at least 64 held-out worlds")
    for name, shape in [("attrs", (b, n, 2)), ("action", (b, 180, n, 2)),
                        ("state", state.shape), ("predicted", state.shape), ("baseline", state.shape)]:
        values = data[name]
        _require(values.shape == shape, f"Invalid {name} shape")
        _require(values.dtype.kind == "f" and np.isfinite(values).all(), f"Invalid {name} values")
    for key in ("predicted", "baseline"):
        _require(np.allclose(data[key][:, 0], state[:, 0], atol=2e-6, rtol=0),
                 f"{key} must start with the observed positions and velocities")

    _require(np.all((attrs >= [.12 - 1e-7, .035 - 1e-7]) &
                    (attrs <= [.38 + 1e-7, .065 + 1e-7])), "Invalid mass or radius")
    impulse = np.linalg.norm(action.astype(float), axis=-1)
    active = impulse > 0
    _require(np.all(active.sum(axis=-1) == (np.arange(180) % 30 == 0)),
             "Expected one impulse every 30 frames and zero elsewhere")
    _require(np.all((impulse[active] >= .025 - 1e-7) & (impulse[active] <= .07 + 1e-7)),
             "Impulse outside the specified range")
    _require(np.max(np.abs(state[..., :2]) + attrs[:, None, :, 1:]) <= .62,
             "Reference trajectory escaped the arena")

    # Recover the test inputs only. This NumPy sampler does not launch Isaac.
    # The simulator maps each arena back from a world-space grid in float32.
    initial, expected_attrs, expected_action = sample(2026121820 + n, b, n)
    for key, recorded, expected, tol in [
        ("initial state", state[:, 0], initial, 2e-6),
        ("attrs", attrs, expected_attrs, 1e-7),
        ("action", action, expected_action, 1e-7),
    ]:
        _require(np.allclose(recorded, expected, atol=tol, rtol=0),
                 f"Unexpected held-out {key} or row order")


def _metrics(state, forecast, radii):
    xy = forecast[:, 1:, :, :2].astype(float)
    error_mm = 1000 * np.linalg.norm(xy - state[:, 1:, :, :2], axis=-1)
    result = {f"fde_{h}_mm": float(error_mm[:, h - 1].mean()) for h in HORIZONS}
    result["ade_mm"] = float(error_mm.mean())

    # Peak penetrations at recorded frames, not continuous collision tests.
    # Keep physically implausible forecasts in the scores.
    i, j = np.triu_indices(xy.shape[2], 1)
    distance = np.linalg.norm(xy[:, :, i] - xy[:, :, j], axis=-1)
    overlap = (radii[:, i] + radii[:, j])[:, None, :] - distance
    intrusion = np.abs(xy) + radii[:, None, :, None] - .6
    result["pair_overlap_mm"] = 1000 * max(0., float(overlap.max()))
    result["wall_intrusion_mm"] = 1000 * max(0., float(intrusion.max()))
    return result


def verify(root):
    """Read full test archives and return the metrics grouped by object count."""
    summary = {}
    for n in (4, 6, 8):
        path = Path(root) / f"replay_{n}.npz"
        try:
            with np.load(path, allow_pickle=False) as archive:
                data = {key: archive[key] for key in ("state", "attrs", "action", "predicted", "baseline")
                        if key in archive}
            _validate(data, n)
            radii = data["attrs"][:, :, 1].astype(float)
            summary[str(n)] = {name: _metrics(data["state"], data[key], radii)
                               for name, key in (("model", "predicted"), ("baseline", "baseline"))}
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return summary


def _compare(computed, saved, path="summary"):
    if isinstance(computed, dict):
        _require(isinstance(saved, dict) and computed.keys() == saved.keys(), f"Wrong keys at {path}")
        for key, value in computed.items():
            _compare(value, saved[key], f"{path}.{key}")
    else:
        _require(type(saved) in (int, float) and np.isclose(computed, saved, atol=1e-7, rtol=1e-9),
                 f"Metric mismatch at {path}: recomputed {computed}, stored {saved}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true", help="Write a fresh summary instead of comparing")
    args = parser.parse_args(argv)
    summary = verify(args.root)
    text = json.dumps(summary, indent=2, allow_nan=False)
    path = args.root / "summary.json"
    if args.write:
        path.write_text(text + "\n", encoding="utf8")
    else:
        _compare(summary, json.loads(path.read_text(encoding="utf8")))
    print(text)


if __name__ == "__main__":
    main()
