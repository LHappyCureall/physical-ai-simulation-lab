"""Experiment driver. The two engines execute in separate Python processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np

from . import network
from .control import HZ, METHODS, NOISE, PROBE, TARGETS, identify, observe, plan, score

SEED = 20261217
SIZES = {"train": 384, "val": 64, "ID": 96, "OOD": 48}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def design():
    rng = np.random.default_rng(SEED)
    splits = {}
    for split, n in SIZES.items():
        limits = ((.35, .34), (.40, .42)) if split == "OOD" else ((.16, .10), (.34, .32))
        splits[split] = rng.uniform(*limits, size=(n, 2))
    splits["val_noise"] = rng.normal(0, NOISE, (SIZES["val"], 18))
    splits["noise"] = rng.normal(0, NOISE, (SIZES["ID"] + SIZES["OOD"], 18))
    return splits


def probe(simulate, params):
    return simulate(*params.T, np.full(len(params), PROBE), HZ)


def train_and_evaluate(out, simulate):
    data = design()
    labels = np.vstack((data["train"], data["val"]))
    x = observe(probe(simulate, labels), 0.)
    train_x, val_x = np.split(x, [SIZES["train"]])
    np.savez_compressed(out / "dataset.npz", **data, train_x=train_x, val_x=val_x)
    weights, history = network.fit(train_x, data["train"], val_x + data["val_noise"], data["val"])
    np.savez(out / "model.npz", **weights)
    dump(out / "learning.json", history)
    best = min(history, key=lambda r: r["val_log_mse"])
    root = Path(os.environ["ISAAC_PATH"])
    dump(out / "freeze.json", {
        "isaac": (root / "VERSION").read_text().strip(), "python": platform.python_version(),
        "numpy": np.__version__, "seed": SEED, "n_objects": SIZES, "best": best,
        "sha256": {f: sha(out / f) for f in ["dataset.npz", "model.npz", "learning.json"]},
    })
    print(f"[frozen] {best}", flush=True)
    evaluate(out, simulate, "physx")


def load_frozen(out):
    lock = json.loads((out / "freeze.json").read_text())
    for f, expected in lock["sha256"].items():
        if sha(out / f) != expected:
            raise ValueError(f"Frozen artifact changed: {f}")
    with np.load(out / "dataset.npz") as data, np.load(out / "model.npz") as model:
        return dict(data), dict(model)


def infer(train, model, x):
    """Non-oracle methods receive no test labels."""
    return {
        "blind": np.tile(np.median(train, axis=0), (len(x), 1)),
        "mlp": network.predict(model, x),
        "fit": identify(x),
    }


def evaluate(out, simulate, engine):
    data, model = load_frozen(out)
    world = np.vstack((data["ID"], data["OOD"]))
    traces = probe(simulate, world)
    clean = observe(traces, 0.)
    x = clean + data["noise"]
    estimates = infer(data["train"], model, x)
    estimates["oracle"] = world
    # Order in the archive is object → target → method.
    predicted = np.stack([estimates[m] for m in METHODS], 1)
    p = np.repeat(predicted[:, None, :, :], len(TARGETS), axis=1).reshape(-1, 2)
    params = np.repeat(world, len(TARGETS) * len(METHODS), axis=0)
    goals = np.tile(np.repeat(TARGETS, len(METHODS)), len(world))
    commands = plan(p, goals)
    results = simulate(*params.T, commands, HZ)
    metrics = score(results, goals)
    disp = results["xyz"][:, ::HZ//60, 0] - results["xyz"][:, :1, 0]
    tail = results["velocity"][:, -1-HZ//10:]
    arrays = dict(clean=clean, probe=x, predicted=predicted, goals=goals, force=commands,
                  x=disp, tail=tail, **metrics)
    np.savez_compressed(out / f"{engine}.npz", **arrays)
    # Preserve full-rate XYZ and velocity locally, ship compact evidence in Git.
    raw = out / "raw"
    raw.mkdir(exist_ok=True)
    np.savez_compressed(raw / f"{engine}.npz", **results)
    np.savez_compressed(raw / f"{engine}_probes.npz", **traces)
    for split, sl in [("ID", slice(0, SIZES["ID"])), ("OOD", slice(SIZES["ID"], None))]:
        print(f"[{engine}/{split}] hits {METHODS}",
              metrics["hit"].reshape(len(world), -1, len(METHODS))[sl].sum((0, 1)), flush=True)
    # Timestep study on identical forces, without querying the controller again.
    mlp = np.arange(len(goals)).reshape(len(world), -1, len(METHODS))[:, :, METHODS.index("mlp")]
    idx = mlp[np.r_[0:24, SIZES["ID"]:SIZES["ID"]+12]].ravel()
    checks = {"idx": idx}
    for hz in (120, 480):
        trace = simulate(*params[idx].T, commands[idx], hz)
        checks[f"x{hz}"] = score(trace, goals[idx], hz)["distance"]
    if engine == "mujoco":
        with np.load(out / "physx.npz") as original:
            fixed = original["force"][mlp.ravel()]
        take = mlp.ravel()
        replay = simulate(*params[take].T, fixed, HZ)
        fixed_metrics = score(replay, goals[take])
        checks.update({f"same_force_{key}": value for key, value in fixed_metrics.items()})
        checks["same_force"] = fixed
    np.savez_compressed(out / f"{engine}_audit.npz", **checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay a frozen PhysX model in MuJoCo")
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out.resolve()
    if not (out / "isaac_complete.txt").exists() or (out / "mujoco.npz").exists():
        raise RuntimeError("Use a completed Isaac run without an existing MuJoCo evaluation")
    import mujoco
    from .mujoco_backend import simulate

    evaluate(out, simulate, "mujoco")
    dump(out / "transfer.json", dict(mujoco=mujoco.__version__, python=platform.python_version(),
                                     numpy=np.__version__, model_sha256=sha(out / "model.npz")))
