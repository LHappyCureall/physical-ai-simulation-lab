"""Package V11 RGB observations and measured PhysX trajectories for offline playback."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


TEMPLATE = Path(__file__).resolve().parents[1] / "docs" / "motion.template.html"
VARIANTS = ("truth", "static", "short", "active", "identified")
LABELS = {"slide", "left", "right", "unknown"}


def _frame(rgb):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, "JPEG", quality=95, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _case(root, row, index, tracks):
    name = f"{index:03d}"
    if row["id"] != name:
        raise ValueError(f"Expected case {name} at row {index}")
    fields = ("id", "truth", "short_prediction", "prediction")
    result = {key: row[key] for key in fields}
    result["mass_prior"] = row["mass_prior"]
    if any(result[key] not in LABELS for key in fields[1:]) or row["truth"] == "unknown":
        raise ValueError(f"Invalid joint label for {name}")
    for field in ("mass_kg", "fitted_kg"):
        value = row[field]
        if value is None and field == "fitted_kg":
            result[field] = None
        elif value is None or not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {field} for {name}")
        else:
            result[field] = float(value)
    with np.load(root / "inputs" / f"{name}.npz", allow_pickle=False) as data:
        rgb = data["rgb"]
    if rgb.ndim != 4 or rgb.shape[0] != 5 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected five RGB probe frames in {name}")
    result["photos"] = [_frame(im) for im in rgb]
    result["tracks"] = []
    for variant, xy in zip(VARIANTS, tracks):
        if variant != "truth":
            score = row[variant + "_mm"]
            result[variant + "_mm"] = score
            if np.isnan(xy).all() and score is None:
                result["tracks"].append(None)
                continue
            error = np.linalg.norm(xy[1:] - tracks[0, 1:], axis=-1).mean() * 1000
            if score is None or score < 0 or not np.isclose(error, score, atol=.0051):
                raise ValueError(f"Check track order and {variant} score for {name}")
        if not np.isfinite(xy).all():
            raise ValueError(f"Nonfinite {variant} trajectory for {name}")
        # Display millimetres. Keep the original full-precision errors in the scorecard.
        result["tracks"].append((xy.astype(float) * 1000).round(3).tolist())
    return result


def build(root, output):
    rows = json.loads((root / "score.json").read_text(encoding="utf-8"))["rows"]
    with np.load(root / "replay.npz", allow_pickle=False) as data:
        time, tracks = data["time"], data["markers"]
        if "variants" in data and tuple(data["variants"]) != VARIANTS:
            raise ValueError("Unexpected replay variant order")
    if not rows or tracks.shape != (len(rows), len(VARIANTS), 73, 2, 2):
        raise ValueError("Expected five two-marker replays per case")
    if time.shape != (73,) or not np.allclose(time, np.arange(73) / 120):
        raise ValueError("Expected a 600 ms replay at 120 Hz including rest")
    cases = [_case(root, row, i, tracks[i]) for i, row in enumerate(rows)]
    template = TEMPLATE.read_text(encoding="utf-8")
    token = "__MOTION_DATA__"
    if template.count(token) != 1:
        raise ValueError("Missing or repeated payload marker")
    payload = json.dumps(cases, separators=(",", ":"), allow_nan=False)
    html = template.replace(token, payload.replace("<", r"\u003c"))
    if len(html.encode("utf-8")) >= 20_000_000:
        raise ValueError("Viewer exceeds 20 MB")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8", newline="\n")
    print(f"{len(rows)} cases, {output.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.root, args.output)
