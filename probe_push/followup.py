"""Fresh-cohort domain randomization and selective inverse dynamics."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import network
from .control import G, PROBE, HZ, NOISE, TARGETS, identify, observe, plan, score
from .experiment import dump, load_frozen, probe, sha

ARMS = ("original", "wide", "guarded", "fit")
GROUPS = {"ID": 96, "heavy": 48, "light": 48}


def design():
    rng = np.random.default_rng(20261218)
    return dict(
        train=rng.uniform([.16, .10], [.41, .43], (384, 2)),
        val=rng.uniform([.16, .10], [.41, .43], (64, 2)),
        val_noise=rng.normal(0, NOISE, (64, 18)),
        ID=rng.uniform([.16, .10], [.34, .32], (96, 2)),
        heavy=rng.uniform([.35, .34], [.40, .42], (48, 2)),
        light=rng.uniform([.135, .075], [.155, .095], (48, 2)),
        noise=rng.normal(0, NOISE, (192, 18)),
    )


def mismatch(params, x):
    """RMS between the observation and a forward rollout of predicted parameters."""
    m, mu = params.T
    dt = 1 / HZ
    velocity = np.zeros(len(m))
    position = np.zeros(len(m))
    errors = []
    for k in range(18 * (HZ // 60)):
        acc = (PROBE / m if k < HZ // 20 else 0.) - G * mu
        velocity = np.maximum(velocity + acc * dt, 0.)
        position += dt * velocity
        if (k+1) % (HZ // 60) == 0:
            errors.append(position - x[:, len(errors)])
    return np.sqrt(np.mean(np.square(errors), axis=0))


def policies(model, wide, x, cutoff):
    base = network.predict(model, x)
    residual = mismatch(base, x)
    flag = residual > cutoff
    guarded = base.copy()
    if flag.any():
        guarded[flag] = identify(x[flag])
    estimates = np.stack([base, network.predict(wide, x), guarded, identify(x)], 1)
    return estimates, residual, flag


def train_followup(out, simulate):
    original, model = load_frozen(out)
    data = design()
    combined = np.vstack([data[name] for name in ("train", "val", *GROUPS)])
    previous = np.vstack([original[name] for name in ("train", "val", "ID", "OOD")])
    all_pairs = np.vstack((combined, previous))
    if len(np.unique(all_pairs, axis=0)) != len(all_pairs):
        raise RuntimeError("Duplicate materials across experiments")
    x = observe(probe(simulate, combined[:448]), 0.)
    np.savez_compressed(out / "second_data.npz", **data, train_x=x[:384], val_x=x[384:])
    wide, history = network.fit(x[:384], data["train"], x[384:] + data["val_noise"], data["val"])
    np.savez(out / "wide.npz", **wide)
    dump(out / "second_learning.json", history)
    val_x = original["val_x"] + original["val_noise"]
    residual = mismatch(network.predict(model, val_x), val_x)
    cutoff = float(np.quantile(residual, .95))
    dump(out / "second_freeze.json", {
        "cutoff_m": cutoff, "seed": 20261218, "best": min(history, key=lambda r: r["val_log_mse"]),
        "sha256": {f: sha(out / f) for f in ["wide.npz", "model.npz", "second_data.npz", "second_learning.json"]},
    })
    print(f"[followup] validation cutoff {cutoff * 1000:.4f} mm", flush=True)
    evaluate(out, simulate, "physx")


def evaluate(out, simulate, engine):
    lock = json.loads((out / "second_freeze.json").read_text())
    for name, expected in lock["sha256"].items():
        if sha(out / name) != expected:
            raise ValueError(f"Changed frozen artifact: {name}")
    _, model = load_frozen(out)
    with np.load(out / "second_data.npz") as data, np.load(out / "wide.npz") as wide:
        world = np.vstack([data[key] for key in GROUPS])
        traces = probe(simulate, world)
        clean = observe(traces, 0.)
        x = clean + data["noise"]
        estimated, residual, flag = policies(model, wide, x, lock["cutoff_m"])
    goals = np.tile(np.repeat(TARGETS, len(ARMS)), len(world))
    p = np.repeat(estimated[:, None, :, :], len(TARGETS), axis=1).reshape(-1, 2)
    commands = plan(p, goals)
    labels = np.repeat(world, len(TARGETS) * len(ARMS), axis=0)
    trace = simulate(*labels.T, commands, HZ)
    metrics = score(trace, goals)
    np.savez_compressed(out / f"second_{engine}.npz", **metrics, force=commands, goals=goals,
                        predicted=estimated, residual=residual, flag=flag, clean=clean, probe=x,
                        x=trace["xyz"][:, ::HZ//60, 0] - trace["xyz"][:, :1, 0],
                        tail=trace["velocity"][:, -1-HZ//10:])
    (out / "raw").mkdir(exist_ok=True)
    np.savez_compressed(out / "raw" / f"second_{engine}.npz", **trace)
    np.savez_compressed(out / "raw" / f"second_{engine}_probes.npz", **traces)
    i = 0
    for group, size in GROUPS.items():
        rows = slice(i, i + size)
        hits = metrics["hit"].reshape(len(world), -1, len(ARMS))[rows].sum((0, 1))
        print(engine, group, ARMS, hits, "routed", int(flag[rows].sum()), flush=True)
        i += size


if __name__ == "__main__":
    from .mujoco_backend import simulate
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out.resolve()
    if not (out / "followup_complete.txt").is_file() or (out / "second_mujoco.npz").exists():
        raise RuntimeError("Expected a new PhysX follow-up awaiting MuJoCo")
    evaluate(out, simulate, "mujoco")
