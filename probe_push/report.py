"""Rebuild the portable HTML, trajectory replay, long-form CSV and summary from evidence."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .control import METHODS, TARGETS
from .experiment import dump
from .followup import ARMS, GROUPS
from .usd_replay import export_replay


def paired(delta, rng):
    # Goals and methods on one object are correlated. Resample objects only.
    per_object = delta.mean(axis=1) * 100
    indices = rng.integers(len(per_object), size=(5000, len(per_object)))
    lower, upper = np.quantile(per_object[indices].mean(1), [.025, .975])
    return [float(x) for x in (per_object.mean(), lower, upper)]


def aggregate(r, y, groups, methods):
    rng = np.random.default_rng(8)
    summary, offset = {}, 0
    for group, n in groups.items():
        objects = slice(offset, offset+n)
        ix = slice(offset*12, (offset+n)*12)
        hits = r["hit"][ix].reshape(n, 3, 4)
        errors = r["error"][ix].reshape(n, 3, 4) * 1000
        deviation = np.abs(r["predicted"][objects] / y[objects, None, :] - 1) * 100
        info = {}
        for k, name in enumerate(methods):
            e = errors[:, :, k]
            info[name] = dict(hits=int(hits[:, :, k].sum()), trials=n*3,
                              by_goal=hits[:, :, k].sum(0).tolist(),
                              mae_mm=float(e.mean()), p95_mm=float(np.quantile(e, .95)),
                              mass_mape=float(deviation[:, k, 0].mean()),
                              mu_mape=float(deviation[:, k, 1].mean()))
        if "flag" in r:
            info["routed_objects"] = int(r["flag"][objects].sum())
            contrasts = [(2, 0), (1, 0), (2, 3)]
        else:
            contrasts = [(1, 0), (1, 2)]
        info["paired_delta_pp_ci95"] = {
            f"{methods[i]}-{methods[j]}": paired(hits[:, :, i].astype(int) - hits[:, :, j], rng)
            for i, j in contrasts
        }
        info["unsettled"] = int((r["speed"][ix] > .01).sum())
        info["max_vertical_deviation_mm"] = float(r["peak_z"][ix].max() * 1000)
        info["max_lateral_drift_mm"] = float(r["drift_y"][ix].max() * 1000)
        summary[group] = info
        offset += n
    return summary


def records(r, y, groups, methods, csv_out, engine, phase):
    offset = 0
    for group, n in groups.items():
        split = "OOD" if group == "heavy" else group
        for local in range(n):
            i = offset + local
            object_id = f"{split}-{local+1:03d}"
            for j, goal in enumerate(TARGETS):
                trial = dict(id=object_id, split=split, mass=float(y[i, 0]), mu=float(y[i, 1]),
                             goal=float(goal), probe=[0.] + r["probe"][i].tolist(), methods={})
                if "flag" in r:
                    trial.update(routed=bool(r["flag"][i]), residual=float(r["residual"][i]))
                for k, name in enumerate(methods):
                    idx = (i*3 + j)*4 + k
                    force, hit = float(r["force"][idx]), bool(r["hit"][idx])
                    trace = r["x"][idx].astype(float)
                    key = "mlp" if name == "original" else name
                    trial["methods"][key] = dict(force=force, hit=hit, x=trace.tolist(),
                                                  end=float(trace[-1]))
                    csv_out.writerow([phase, engine, group, object_id, *y[i], goal, name,
                                      *r["predicted"][i, k], force, trace[-1],
                                      float(r["error"][idx])*1000, r["speed"][idx], int(hit),
                                      trial.get("routed", ""), trial.get("residual", "")])
                yield trial
        offset += n


def audit(root, engine, result):
    with np.load(root / f"{engine}_audit.npz") as check:
        x = result["distance"][check["idx"]]
        audit_data = {}
        for hz in [120, 480]:
            delta = np.abs(x - check[f"x{hz}"]) * 1000
            audit_data[str(hz)] = dict(n=len(x), mean_mm=float(delta.mean()), max_mm=float(delta.max()))
        if engine == "mujoco":
            with np.load(root / "physx.npz") as src:
                delta = np.abs(src["distance"][1::4] - check["same_force_distance"]) * 1000
                audit_data["unchanged_physx_mlp_force"] = dict(
                    n=len(delta), mean_mm=float(delta.mean()), max_mm=float(delta.max()),
                    hits=int(check["same_force_hit"].sum()))
    return audit_data


def build(root):
    template = Path(__file__).resolve().parents[1] / "docs" / "replay.template.html"
    cutoff = json.loads((root / "second_freeze.json").read_text())["cutoff_m"]
    payload, report = {"cutoff": cutoff}, {}
    with (root / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["phase", "engine", "group", "object", "kg", "mu", "target_m", "policy",
                         "estimated_kg", "estimated_mu", "force_N", "final_x_m", "abs_error_mm",
                         "max_tail_speed_m_s", "hit", "guard_routed", "original_probe_rmse_m"])
        for phase, prefix, file, groups, methods in [
            ("first", "", "dataset.npz", {"ID": 96, "OOD": 48}, METHODS),
            ("second", "second_", "second_data.npz", GROUPS, ARMS),
        ]:
            report[phase], payload[phase] = {}, {}
            with np.load(root / file) as d:
                y = np.vstack([d[g] for g in groups])
            for engine in ("physx", "mujoco"):
                with np.load(root / f"{prefix}{engine}.npz") as archive:
                    r = dict(archive)
                stats = aggregate(r, y, groups, methods)
                if phase == "first":
                    stats["audit"] = audit(root, engine, r)
                report[phase][engine] = stats
                cases = list(records(r, y, groups, methods, writer, engine, phase))
                if phase == "first" and engine == "physx":
                    for case in (cases[1], cases[96*3+1]):
                        export_replay(root / (case["id"] + ".usda"), case)
                # Encode X in micrometres for the web view. Preserve the exact endpoint.
                for c in cases:
                    for row in c["methods"].values():
                        v = np.rint(np.asarray(row["x"]) * 1e6).astype(int).tolist()
                        while len(v) > 1 and v[-1] == v[-2]:
                            v.pop()
                        row["x"] = v
                payload[phase][engine] = cases
    dump(root / "summary.json", report)
    html = template.read_text(encoding="utf8")
    if html.count("__DATA__") != 1:
        raise ValueError("Invalid replay template")
    blob = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (root / "replay.html").write_text(html.replace("__DATA__", blob), encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    build(parser.parse_args().run)
