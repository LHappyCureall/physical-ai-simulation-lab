"""Build a self-contained V12 action selection replay from recorded trials."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


TEMPLATE = Path(__file__).resolve().parents[1] / "docs" / "joint.template.html"
TRACKS = ("truth", "learned", "v11")
SHAPES = {
    "labels": (24,),
    "goal": (24, 2, 2),
    "probe": (24, 5, 2, 2),
    "actions": (24, 8, 40, 2),
    **{key: (24, 8, 40, 2, 2) for key in TRACKS},
}


def _photo(path):
    with np.load(path, allow_pickle=False) as data:
        rgb = data["rgb"]
    if rgb.shape != (5, 320, 480, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Invalid V11 observation in {path}")
    stream = BytesIO()
    Image.fromarray(rgb[-1]).save(stream, "JPEG", quality=95, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _read(root, split):
    n = 24 if split == "camera" else 96
    if split == "camera":
        with np.load(root / "viewer.npz", allow_pickle=False) as raw:
            values = {key: raw[key] for key in SHAPES}
    else:
        from joint_lab.data import load, sensor
        x, a = load(root / "evaluation", split)
        rows = json.loads((root/split/"scores.json").read_text())["panels"]
        with np.load(root/split/"predictions.npz") as pred:
            values = dict(probe=sensor(x, split), actions=a[:, :8, 4:], goal=x[:, 8, -1],
                          truth=x[:, :8, 5:], labels=np.array([r["mechanism"] for r in rows]),
                          learned=pred["learned"], v11=pred["v11"])
    for key, array in values.items():
        if array.shape != (n, *SHAPES[key][1:]):
            raise ValueError(f"{key} requires shape {SHAPES[key]}, found {array.shape}")
        if key == "labels":
            if not set(array.tolist()) <= {"slide", "left", "right"}:
                raise ValueError("Unrecognised panel type")
        elif array.dtype.kind != "f" or not np.isfinite(array).all():
            raise ValueError(f"Invalid numeric values for {key}")
    return values


def _world(data, index, photos):
    goal = data["goal"][index].astype(float)
    truth = data["truth"][index]
    plans = []
    for j, action in enumerate(data["actions"][index]):
        plan = {"action": action.astype(float).round(5).tolist()}
        for key in TRACKS:
            xy = data[key][index, j].astype(float)
            miss = np.linalg.norm(xy[-1] - goal, axis=-1).mean()
            error = np.linalg.norm(xy - truth[j], axis=-1).mean()
            # Full precision for ranking. Only plotted positions are rounded.
            plan[key] = dict(miss=float(miss)*1000, error=float(error)*1000,
                             xy=(xy.astype(float)*1000).round(3).tolist())
        plans.append(plan)
    best = {key: min(range(8), key=lambda j: plans[j][key]["miss"]) for key in TRACKS}
    return dict(id=f"{index:03d}", kind=str(data["labels"][index]),
                probe=(data["probe"][index].astype(float)*1000).round(3).tolist(),
                photo=_photo(photos / f"{index:03d}.npz") if photos else None,
                goal=(goal.astype(float)*1000).round(3).tolist(), plans=plans, best=best)


def build(root, output):
    cases = {}
    for split in ("camera", "test", "shift"):
        data = _read(root, split)
        photos = root.parent / "motion" / "test" / "inputs" if split == "camera" else None
        cases[split] = [_world(data, i, photos) for i in range(len(data["labels"]))]
        rows = json.loads((root/split/"scores.json").read_text())["panels"]
        for case, row in zip(cases[split], rows, strict=True):
            if case["best"]["learned"] != row["learned"]["choice"] or case["best"]["truth"] != row["best"]:
                raise ValueError("Plan ranking differs from recorded score")
    source = TEMPLATE.read_text(encoding="utf-8")
    token = "__JOINT_DATA__"
    if source.count(token) != 1:
        raise ValueError("Expected one viewer data placeholder")
    payload = json.dumps(cases, separators=(",", ":"), allow_nan=False)
    page = source.replace(token, payload.replace("<", r"\u003c"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8", newline="\n")
    count = sum(map(len, cases.values()))
    print(f"{count} worlds, {count*8} candidate plans, "
          f"{output.stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.root, args.output)
