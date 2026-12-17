"""Read-only NumPy audit of Experiments 01 and 02. No simulator needed.

Frozen training files are hash-checked. Test archives are checked for internal
consistency, not authenticated. Summary-only timestep and transfer replays
cannot independently establish how the simulator produced those trajectories.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    for key, value in arrays.items():
        _require(np.isfinite(value).all(), f"{path.name}: nonfinite {key}")
    return arrays


def _check(key, actual, expected, atol=1e-10):
    _require(np.shape(actual) == np.shape(expected), f"{key}: unexpected shape")
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-10,
                               equal_nan=False, err_msg=key)


def _features(x):
    # Refit both polynomial windows from scratch, without network.py.
    parts = [x]
    for end in (9, 18):
        t = np.arange(3, end + 1) / 60
        design = np.column_stack((t - .025, t**2))
        parts.append(np.linalg.lstsq(design, x[:, 2:end].T, rcond=None)[0].T)
    return np.hstack(parts)


def _mlp(model, x):
    z = (_features(x) - model["x_mean"]) / model["x_scale"]
    h = np.tanh(z @ model["w1"] + model["b1"])
    return np.exp((h @ model["w2"] + model["b2"]) * model["y_scale"] + model["y_mean"])


def _inverse(x):
    """Independent least-squares check for this experiment's sliding probes.

    Integrate unit velocity increments up to each candidate stop. Solve in
    each positive-acceleration cone and on its boundary. If the unrestricted
    optimum lies in the physical box it is also the constrained optimum.
    """
    step = np.arange(1, 73)
    increments = np.column_stack((step.clip(max=12), -step)) / 240**2
    cost = np.full(len(x), np.inf)
    answer = np.zeros((len(x), 2))
    for k in step[11:]:
        design = np.cumsum(increments * (step[:, None] <= k), axis=0)[3::4]
        a, b = np.linalg.lstsq(design, x.T, rcond=None)[0]
        good = (b > 0) & (12*a >= k*b) & ((k == 72) | (12*a <= (k+1)*b))
        candidates = [(a, b, good)]
        if k > 12:
            direction = design @ np.array([k / 12, 1.])
            scale = (x @ direction) / (direction @ direction)
            candidates.append((scale * (k / 12), scale, scale > 0))
        for a, b, feasible in candidates:
            errors = np.column_stack((a, b)) @ design.T - x
            sse = np.sum(errors**2, axis=1)
            take = feasible & (sse < cost)
            cost[take] = sse[take]
            answer[take, 0] = 5 / a[take]
            answer[take, 1] = b[take] / 9.81
    _require(((answer >= [.08, .03]) & (answer <= [.65, .80])).all(),
             "A test probe requires an active box constraint; independent fit inconclusive")
    return answer


def _splits(data, second):
    rng = np.random.default_rng(20261218 if second else 20261217)
    high = (.41, .43) if second else (.34, .32)
    for key, n in (("train", 384), ("val", 64)):
        _check(key, data[key], rng.uniform((.16, .10), high, (n, 2)))
        _require(data[key + "_x"].shape == (n, 18), f"Wrong {key} trace shape")
    # The two cohorts draw validation noise at different points in the sequence.
    if second:
        _check("val_noise", data["val_noise"], rng.normal(0, .0005, (64, 18)))
    _check("ID", data["ID"], rng.uniform((.16, .10), (.34, .32), (96, 2)))
    heavy = "heavy" if second else "OOD"
    _check(heavy, data[heavy], rng.uniform((.35, .34), (.40, .42), (48, 2)))
    if second:
        _check("light", data["light"], rng.uniform((.135, .075), (.155, .095), (48, 2)))
    else:
        _check("val_noise", data["val_noise"], rng.normal(0, .0005, (64, 18)))
    _check("noise", data["noise"], rng.normal(0, .0005, (192 if second else 144, 18)))


def _frozen(root, second=False):
    prefix = "second_" if second else ""
    meta = json.loads((root / f"{prefix}freeze.json").read_text())
    dataset = "second_data.npz" if second else "dataset.npz"
    weights = "wide.npz" if second else "model.npz"
    learning = f"{prefix}learning.json"
    if second:
        _require(meta["seed"] == 20261218, "Wrong follow-up seed")
    else:
        sizes = {"train": 384, "val": 64, "ID": 96, "OOD": 48}
        _require(meta["seed"] == 20261217 and meta["n_objects"] == sizes, "Wrong seed or splits")
    for name in {dataset, weights, learning, "model.npz"}:
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        _require(digest == meta["sha256"][name], f"SHA-256 mismatch: {name}")
    data = _read(root / dataset)
    model = _read(root / weights)
    _splits(data, second)

    x, y = _features(data["train_x"]), np.log(data["train"])
    _check("x_mean", model["x_mean"], x.mean(0))
    _check("y_mean", model["y_mean"], y.mean(0))
    _check("x_scale", model["x_scale"], x.std(0) * np.sqrt([18]*18 + [1]*4))
    _check("y_scale", model["y_scale"], y.std(0))
    history = json.loads((root / learning).read_text())
    _require([r["epoch"] for r in history] == list(range(1, 901)), "Incomplete learning curve")
    losses = np.array([[r["train_log_mse"], r["val_log_mse"]] for r in history])
    _require(np.isfinite(losses).all() and (losses >= 0).all(), "Invalid learning curve")
    best = history[losses[:, 1].argmin()]
    _require(best == meta["best"], "Selected epoch is not the validation minimum")
    val = _mlp(model, data["val_x"] + data["val_noise"])
    _check("checkpoint loss", np.mean(np.log(val / data["val"])**2), best["val_log_mse"], 1e-13)
    print(f"Frozen inputs and checkpoint verified (epoch {best['epoch']})")
    return data, model, meta


def _raw(path, results, probes):
    raw = _read(path)
    pos, vel = raw["xyz"], raw["velocity"]
    shape = (len(results["probe"] if probes else results["goals"]), 721, 3)
    _require(pos.shape == vel.shape == shape, f"{path.name}: incomplete raw trajectories")
    # Contact stabilization in PhysX can move the center by a few microns.
    _check("initial position", pos[:, 0], np.tile([0., 0., .01], (shape[0], 1)), 1e-4)
    _check("initial speed", vel[:, 0], np.zeros_like(vel[:, 0]), 1e-4)
    _check("integration", np.diff(pos, axis=1), vel[:, 1:] / 240, 1e-5)
    if probes:
        x = pos[:, :, 0].astype(float)
        _check("clean", results["clean"], x[:, 4:73:4] - x[:, :1])
    else:
        _check("x", results["x"], pos[:, ::4, 0] - pos[:, :1, 0])
        _check("tail", results["tail"], vel[:, -25:])
        _check("peak_z", results["peak_z"], np.abs(pos[:, :, 2] - .01).max(1))
        _check("drift_y", results["drift_y"], np.abs(pos[:, :, 1]).max(1))


def _outcomes(results, goals, prefix=""):
    error = np.abs(results[prefix + "distance"] - goals)
    speed = results[prefix + "speed"]
    _check(prefix + "error", results[prefix + "error"], error)
    for key in ("speed", "peak_z", "drift_y"):
        values = results[prefix + key]
        _require(values.shape == goals.shape and (values >= 0).all(), f"Invalid {prefix}{key}")
    hit = (error <= .020) & (speed <= .010)
    np.testing.assert_array_equal(results[prefix + "hit"], hit, strict=True)
    return hit


def _observations(root, name, data):
    r = _read(root / f"{name}.npz")
    _require(r["clean"].shape == data["noise"].shape, f"{name}: wrong probe count")
    _check("probe", r["probe"], r["clean"] + data["noise"])
    return r


def _rollouts(root, name, r, estimates):
    _check("predicted", r["predicted"], estimates)
    # Independent object × goal × method layout and positive root of d(F).
    goals = np.tile(np.repeat([.18, .35, .55], 4), len(estimates))
    _check("goals", r["goals"], goals)
    m, mu = np.tile(estimates, (1, 3, 1)).reshape(-1, 2).T
    half = 9.81 * mu / 2
    force = m * (half + np.sqrt(half**2 + 4 * half * goals / .05**2))
    _check("force", r["force"], force.clip(0, 20))
    _require(r["x"].shape == (len(goals), 181) and r["tail"].shape == (len(goals), 25, 3),
             "Incomplete compact trajectories")
    _check("x(0)", r["x"][:, 0], np.zeros(len(goals)))
    _check("distance", r["distance"], r["x"][:, -1])
    _check("speed", r["speed"], np.sqrt((r["tail"]**2).sum(2).max(1)))
    hits = _outcomes(r, goals).reshape(len(estimates), 3, 4)
    raw = root / "raw"
    if raw.exists():
        _raw(raw / f"{name}_probes.npz", r, True)
        _raw(raw / f"{name}.npz", r, False)
    return hits


def _engine(root, name, data, model, fixed=None):
    r = _observations(root, name, data)
    audit = _read(root / f"{name}_audit.npz")
    test = np.vstack((data["ID"], data["OOD"]))
    blind = np.tile(np.median(data["train"], axis=0), (144, 1))
    estimates = np.stack((blind, _mlp(model, r["probe"]), _inverse(r["probe"]), test), axis=1)
    hits = _rollouts(root, name, r, estimates)

    goals = r["goals"]
    mlp = np.arange(1, len(goals), 4)
    selected = np.r_[mlp[:24*3], mlp[96*3:108*3]]
    np.testing.assert_array_equal(audit["idx"], selected)
    for key in ("x120", "x480"):
        _require(audit[key].shape == selected.shape, f"Incomplete {key} replay")
    if fixed is not None:
        np.testing.assert_array_equal(audit["same_force"], fixed)
        _outcomes(audit, goals[mlp], "same_force_")
    print(f"{name} hits [blind, mlp, fit, oracle] "
          f"ID {hits[:96].sum((0, 1))}/288, OOD {hits[96:].sum((0, 1))}/144")
    return r["force"][mlp]


def _residual(params, x):
    # Closed-form velocity before/after release, then sum over all 72 steps.
    k = np.arange(1, 73)
    speed = 5 * k.clip(max=12) / params[:, :1] - 9.81 * params[:, 1:] * k
    position = np.cumsum(speed.clip(min=0), axis=1)[:, 3::4] / 240**2
    return np.linalg.norm(position - x, axis=1) / np.sqrt(18)


def _followup(root, original, model):
    _require((root / "followup_complete.txt").read_text().strip() == "OK",
             "Follow-up did not finish")
    data, wide, meta = _frozen(root, second=True)
    pairs = np.vstack([original[k] for k in ("train", "val", "ID", "OOD")] +
                      [data[k] for k in ("train", "val", "ID", "heavy", "light")])
    _require(len(np.unique(pairs, axis=0)) == len(pairs), "Repeated material pair")
    val = original["val_x"] + original["val_noise"]
    cutoff = np.percentile(_residual(_mlp(model, val), val), 95)
    _check("validation cutoff", meta["cutoff_m"], cutoff, 1e-13)
    print(f"Distinct materials: {len(pairs)}. Validation cutoff: {1000*cutoff:.6f} mm")
    for name in ("second_physx", "second_mujoco"):
        if name == "second_mujoco" and not ((root / f"{name}.npz").exists()
                                            or any((root / "raw").glob(f"{name}*"))):
            continue
        r = _observations(root, name, data)
        x = r["probe"]
        base, fit = _mlp(model, x), _inverse(x)
        residual = _residual(base, x)
        _check("residual", r["residual"], residual, 1e-13)
        flag = residual > cutoff
        np.testing.assert_array_equal(r["flag"], flag, strict=True)
        guarded = np.where(flag[:, None], fit, base)
        estimates = np.stack((base, _mlp(wide, x), guarded, fit), axis=1)
        hits = _rollouts(root, name, r, estimates)
        print(f"{name} hits [original, wide, guarded, fit]")
        for key, rows in (("ID", slice(96)), ("heavy", slice(96, 144)), ("light", slice(144, 192))):
            print(f"  {key} {hits[rows].sum((0, 1))}/{3*len(hits[rows])}, routed {flag[rows].sum()}")
    print("Experiment 02 checks passed")


def verify(root):
    root = Path(root)
    _require((root / "isaac_complete.txt").read_text().strip() == "OK"
             and not (root / "failed.txt").exists(), "Isaac run did not finish")
    print("Checking compact + raw traces" if (root / "raw").exists() else "Checking compact traces")
    data, model, meta = _frozen(root)
    fixed = _engine(root, "physx", data, model)
    if any((root / f).exists() for f in ("mujoco.npz", "mujoco_audit.npz", "transfer.json",
                                          "raw/mujoco.npz", "raw/mujoco_probes.npz")):
        transfer = json.loads((root / "transfer.json").read_text())
        _require(transfer["model_sha256"] == meta["sha256"]["model.npz"], "Transfer model hash mismatch")
        _engine(root, "mujoco", data, model, fixed)
    print("Experiment 01 checks passed")
    if any(root.glob("second_*")) or (root / "followup_complete.txt").exists():
        _followup(root, data, model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    verify(parser.parse_args().run)
