"""Package V11 results or recompute all scores from the released observations and poses."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
from .motion_protocol import (FRAMES, HZ, MASS, SNAPS, VARIANTS, Z, cases, label, markers)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def close(a, b, atol=1e-7):
    if np.shape(a) != np.shape(b) or not np.allclose(a, b, atol=atol, rtol=0):
        raise ValueError("Mismatched or nonfinite data")


def check_track(pose, xy, model):
    """Rebuild marker tracks independently of the reported errors."""
    close(pose[:, 2], np.full(len(pose), Z), .002)
    close(np.linalg.norm(pose[:, 3:], axis=1), np.ones(len(pose)), 1e-5)
    close(pose[0, :2], model["center"], 1e-5)
    close(markers(pose, model["width"]), xy)
    if np.linalg.norm(xy-xy[0], axis=-1).max() < .01:
        raise ValueError("Stationary replay")


def summary(rows):
    def mean(field):
        xs = [r[field] for r in rows if r[field] is not None]
        return float(np.mean(xs)) if xs else None

    # Resample whole matched triplets, not independent frames or individual markers.
    groups = sorted({r["group"] for r in rows})
    delta = np.array([np.mean([r["active_mm"]-r["identified_mm"] for r in rows
                               if r["group"] == g]) for g in groups])
    bootstrap = np.random.default_rng(11071).choice(delta, (10000, len(groups))).mean(axis=1)
    return dict(n=len(rows), groups=len(groups),
        accuracy_counts={key: sum(r["truth"] == r[key] for r in rows)
                         for key in ("static_prediction", "short_prediction", "prediction")},
        abstentions={key: sum(r[key] == "unknown" for r in rows)
                     for key in ("short_prediction", "prediction")},
        mean_mm={key: mean(key+"_mm") for key in VARIANTS[1:]},
        within_5mm={k: sum(r[k+"_mm"] <= 5. for r in rows) for k in VARIANTS[1:]},
        worst_identified_mm=max(r["identified_mm"] for r in rows),
        mass_mape_pct=mean("mass_ape_pct"),
        mass_fallbacks=sum(r["mass_prior"] for r in rows),
        axis_mean_deg=mean("axis_deg"), pivot_mean_mm=mean("pivot_mm"),
        pivot_count=sum(r["pivot_mm"] is not None for r in rows),
        axis_count=sum(r["axis_deg"] is not None for r in rows),
        improved_by_mass=sum(r["identified_mm"] < r["active_mm"] for r in rows),
        mass_gain_mm=float(delta.mean()),
        group_bootstrap95_mm=np.quantile(bootstrap, [.025, .975]).tolist())


def score(root, split):
    truth = read(root/"truth.json")
    if truth != cases(split):
        raise ValueError("Ground truth does not match split")
    specs = read(root/"models.json")
    n = len(truth)
    if [m["id"] for m in specs] != [f"{i:03}" for i in range(n)]:
        raise ValueError("Incomplete predictions")
    with np.load(root/"replay.npz") as f:
        xy, poses, mass = f["markers"], f["pose"], f["mass"]
        if (tuple(f["variants"]) != VARIANTS or xy.shape != (n, 5, FRAMES, 2, 2)
                or poses.shape != (n, 5, FRAMES, 7) or mass.shape != (n, 5)):
            raise ValueError("Wrong replay shape or variant order")
        close(f["time"], np.arange(FRAMES)/HZ)
    with np.load(root/"probe.npz") as f:
        ref, probe = f["markers"], f["pose"]
        close(f["time"], np.arange(SNAPS[-1]+1)/HZ)
    with np.load(root/"tracks.npz") as f:
        measured = f["xyz"][..., :2]
    if (ref.shape != (n, 25, 2, 2) or probe.shape != (n, 25, 7)
            or measured.shape != (n, 5, 2, 2)):
        raise ValueError("Wrong probe shape")
    distances = np.linalg.norm(measured-ref[:, SNAPS], axis=-1)*1000
    seen = distances[np.isfinite(distances)]
    error = np.linalg.norm(xy[:, 1:, 1:] - xy[:, :1, 1:], axis=-1).mean((2, 3))*1000
    rows = []
    for i, (answer, spec) in enumerate(zip(truth, specs)):
        check_track(probe[i], ref[i], answer)
        for j, key in enumerate(VARIANTS):
            model = answer if j == 0 else spec[key]["model"]
            check_track(poses[i, j], xy[i, j], model)
            close(mass[i, j], model.get("mass", MASS))
        active = spec["active"]["model"]
        joint = dict(spec["identified"]["model"])
        fitted = joint.pop("mass")
        if joint != active:
            raise ValueError("Mass trial changed geometry")
        guess = "unknown" if spec["active"]["fallback"] else label(active)
        early = "unknown" if spec["short"]["fallback"] else label(spec["short"]["model"])
        pivot = axis = None
        if not spec["active"]["fallback"] and answer["kind"] == active["kind"]:
            if guess == "slide":
                u = np.clip(np.dot(answer["axis"], active["axis"]), -1., 1.)
                axis = float(np.degrees(np.arccos(u)))
            else:
                pivot = float(1000*np.linalg.norm(np.array(active["pivot"])-answer["pivot"]))
        rows.append(dict(id=spec["id"], group=answer["group"], truth=label(answer),
            static_prediction=label(spec["static"]["model"]), short_prediction=early,
            prediction=guess, axis_deg=axis, pivot_mm=pivot, mass_kg=answer["mass"],
            fitted_kg=fitted, mass_prior=spec["identified"]["mass_prior"],
            mass_ape_pct=100*abs(fitted/answer["mass"]-1),
            **{k+"_mm": float(v) for k, v in zip(VARIANTS[1:], error[i])}))
    return dict(split=split, detected=int(seen.size), total=int(distances.size),
                tracking_mean_mm=float(seen.mean()) if seen.size else None,
                summary=summary(rows), rows=rows)


def package(root, split, sources):
    capture, estimate, replay = sources
    for folder in [capture, replay]:
        if (folder/"complete.txt").read_text().strip() != "OK":
            raise ValueError("Incomplete Isaac Sim run")
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(capture/"inputs", root/"inputs")
    for file in (capture/"truth.json", capture/"probe.npz", estimate/"models.json",
                 estimate/"tracks.npz", replay/"replay.npz"):
        shutil.copyfile(file, root/file.name)
    with zipfile.ZipFile(root/"panels.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for i in range(len(cases(split))):
            for variant in VARIANTS:
                name = f"{i:03}_{variant}.usda"
                z.write(replay/"usd"/name, name)


def compare(value, expected):
    """Allow round-off between BLAS builds without weakening structural checks."""
    if isinstance(value, dict):
        if not isinstance(expected, dict) or value.keys() != expected.keys():
            raise ValueError("Published keys mismatch")
        for k in value:
            compare(value[k], expected[k])
    elif isinstance(value, list):
        if not isinstance(expected, list) or len(value) != len(expected):
            raise ValueError("Published length mismatch")
        for x, y in zip(value, expected):
            compare(x, y)
    elif isinstance(value, float):
        close(value, expected, 1e-6)
    elif value != expected:
        raise ValueError("Published value mismatch")


def verify(root, split):
    from .motion_predict import estimate, observe
    specs = read(root/"models.json")
    paths = sorted((root/"inputs").glob("*.npz"))
    if [p.stem for p in paths] != [s["id"] for s in specs]:
        raise ValueError("Input roster mismatch")
    tracks = np.array([observe(p) for p in paths])
    with np.load(root/"tracks.npz") as data:
        np.testing.assert_allclose(tracks, data["xyz"], rtol=0., atol=1e-8, equal_nan=True)
    for spec, points in zip(specs, tracks):
        compare(dict(id=spec["id"], **estimate(points[..., :2])), spec)
    with zipfile.ZipFile(root/"panels.zip") as z:
        if z.testzip() or sorted(z.namelist()) != sorted(
                f"{i:03}_{v}.usda" for i in range(len(specs)) for v in VARIANTS):
            raise ValueError("Invalid USD archive")
    report = score(root, split)
    compare(report, read(root/"score.json"))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("split", choices=("dev", "test"))
    ap.add_argument("--pack", type=Path, nargs=3, metavar=("PULL", "PREDICT", "REPLAY"))
    args = ap.parse_args()
    if args.pack:
        package(args.root, args.split, args.pack)
        raw = json.dumps(score(args.root, args.split), allow_nan=False, indent=2)
        (args.root/"score.json").write_text(raw+"\n", newline="\n")
    result = verify(args.root, args.split)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
