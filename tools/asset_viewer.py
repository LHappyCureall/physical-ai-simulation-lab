"""Package three Isaac Sim asset captures into a single offline HTML file.

python tools/asset_viewer.py reference/assets reference/assets/index.html
"""
import argparse
import base64
import json
import math
from pathlib import Path


TEMPLATE = Path(__file__).resolve().parents[1] / "docs/assets.template.html"
CHANNELS = {"canopy": "lift_mm", "player": "lid_deg", "pepper": "stem_m"}


def media(path, kind):
    raw = path.read_bytes()
    if not raw:
        raise ValueError(f"Empty {path}")
    return f"data:{kind};base64," + base64.b64encode(raw).decode("ascii")


def load_capture(folder, name):
    folder = folder / name
    trace = json.loads((folder / "trace.json").read_text(encoding="utf-8"))
    mesh = json.loads((folder / "mesh.json").read_text(encoding="utf-8"))
    t = trace["time"]
    if (len(t) != 121 or any(not math.isclose(x, i/30, abs_tol=1e-5)
                              for i, x in enumerate(t))):
        raise ValueError(f"{name} needs 121 timestamps at 30 Hz")
    if CHANNELS[name] not in trace["samples"]:
        raise ValueError(f"{name} missing {CHANNELS[name]}")
    for key, data in trace["samples"].items():
        if len(data) != len(t) or not all(map(math.isfinite, data)):
            raise ValueError(f"{name} invalid channel {key}")
    if not mesh or not any(not x.get("hidden") for x in mesh):
        raise ValueError(f"No visible parts in {name}")
    for part in mesh:
        v, f = part["vertices"], part["indices"]
        if (not v or not f or len(v) % 3 or len(f) % 3 or
                not all(map(math.isfinite, v)) or
                not all(isinstance(i, int) and 0 <= i < len(v)//3 for i in f) or
                len(part["color"]) != 3 or not all(0 <= c <= 1 for c in part["color"])):
            raise ValueError(f"Malformed triangle mesh in {name}/{part['name']}")
    return dict(name=name, mesh=mesh, trace=trace,
                poster=media(folder / "still.jpg", "image/jpeg"),
                video=media(folder / "demo.mp4", "video/mp4"))


def build(folder, output):
    captures = [load_capture(folder, name) for name in CHANNELS]
    payload = json.dumps(captures, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count("__CAPTURES__") != 1:
        raise ValueError("Missing template marker")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(template.replace("__CAPTURES__", payload), encoding="utf-8")
    print(f"Packaged {output} ({output.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("reference/assets"))
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    build(args.folder, args.output or args.folder / "index.html")
