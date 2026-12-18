"""Illustrate three camera views and the measured drop test.

python tools/bay_figure.py runs/bay2 reference/bay/study.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from .franka_video import font
else:
    from franka_video import font


PAPER, INK, GRID, MUTED = "#f8f7f1", "#142f32", "#ced7d1", "#476361"
TEAL, JADE, ORANGE, CORAL = "#007568", "#86e4c6", "#c64614", "#ff9569"


def observations(root):
    images = []
    for name in ("fit0", "fit1", "hold_recovered"):
        with np.load(root / f"{name}.npz", allow_pickle=False) as archive:
            rgb = archive["rgb"]
        if rgb.shape != (540, 960, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Invalid RGB capture in {name}")
        images.append(Image.fromarray(rgb))
    with np.load(root / "physics.npz", allow_pickle=False) as archive:
        if archive["name"].tolist() != ["source", "recovered", "filled"]:
            raise ValueError("Expected reference, reconstructed and plugged crates")
        t, pose = archive["t"], archive["pose"].astype(float)
    np.testing.assert_allclose(t, np.arange(361)/120, atol=1e-7)
    if pose.shape != (361, 3, 4, 7) or not np.isfinite(pose).all():
        raise ValueError("Invalid trajectory")
    # The crate's body origin lies on its bottom face. The chart uses
    # vertical centre height, independent of each world's X translation.
    relative = 1000*(pose[:, :, 3, :3]-pose[:, :, 0, :3])
    layout = json.loads((root/"layout.json").read_text(encoding="utf-8"))
    crate = next(entry for entry in layout if entry["kind"] == "crate")
    return images, t, relative, crate


def render(root, output):
    images, t, relative, crate = observations(root)
    z = relative[:, :, 2]
    im = Image.new("RGB", (1800, 1110), PAPER)
    d = ImageDraw.Draw(im)

    def text(x, y, message, size=26, color=INK, weight="body", where="lm"):
        d.text((x, y), message, font=font(size, weight), fill=color, anchor=where)

    def line(a, b, color=GRID, width=2):
        d.line((a, b), fill=color, width=width)

    text(48, 55, "Can the reconstructed crate hold a ball?", 54, INK, "bold")
    text(1752, 56, "ISAAC SIM  /  WORKSHOP", 25, TEAL, "mono", "rm")
    text(50, 120, "Two RGB-D views recover the scene. An invisible collider changes where the ball lands.", 32, MUTED)
    line((48, 165), (1752, 165), INK, 3)
    captions = ("Input  ·  Overhead", "Input  ·  Oblique", "Reconstruction  ·  Held-out view")
    for i, (view, label) in enumerate(zip(images, captions)):
        left = 48 + 576*i
        text(left, 207, f"0{i+1}", 27, TEAL, "mono")
        text(left+53, 207, label, 29, INK, "bold")
        im.paste(view.resize((552, 310), Image.Resampling.LANCZOS), (left, 241))

    text(48, 614, "Ball centre above the crate base", 36, INK, "bold")
    text(1040, 614, "120 Hz", 26, MUTED, "mono", "rm")
    # Source markers make both coincident trajectories visible.
    rows = ((48, INK, "Source"), (277, TEAL, "Reconstruction"), (668, ORANGE, "Hidden collider"))
    for i, (x, color, name) in enumerate(rows):
        if i:
            line((x, 679), (x+51, 679), color, 7)
        else:
            for dx in (7, 25, 43):
                d.ellipse((x+dx-5, 674, x+dx+5, 684), fill=color)
        text(x+66, 678, name, 27, color, "bold")

    def X(sec):
        return int(round(122+910*sec/3))

    def Y(height):
        return int(round(1012-285*height/700))

    for value in range(0, 601, 200):
        y = Y(value)
        line((X(0), y), (X(3), y))
        text(100, y, str(value), 24, MUTED, "mono", "rm")
    text(100, 721, "mm", 23, MUTED, "mono", "rm")
    for sec in range(4):
        text(X(sec), 1052, f"{sec} s", 25, MUTED, "mono", "mm")
    for y in range(763, Y(0), 16):
        line((X(1), y), (X(1), y+8), MUTED, 3)
    text(X(0)+12, 729, "Release", 25, MUTED, "bold")
    text(X(1), 729, "Push crate", 25, MUTED, "bold", "mm")
    for branch, color in ((2, ORANGE), (1, TEAL)):
        d.line([(X(sec), Y(h)) for sec, h in zip(t, z[:, branch])], fill=color, width=8, joint="curve")
    for sec, value in zip(t[::12], z[::12, 0]):
        x, y = X(sec), Y(value)
        d.ellipse((x-6, y-6, x+6, y+6), fill=INK, outline=PAPER, width=2)
    text(X(3)-8, Y(z[-1, 2])-30, f"{z[-1, 2]:.2f} mm", 29, ORANGE, "bold", "rm")
    text(X(3)-8, Y(z[-1, 1])-30, f"{z[-1, 1]:.2f} mm", 29, TEAL, "bold", "rm")

    # Schematic X-Z sections. The ball follows the final measured offset.
    # The wall thickness, sphere and hidden plug match catalog.py and bay.py.
    d.rounded_rectangle((1112, 588, 1752, 1070), 24, fill=INK)
    text(1146, 643, "Same visible geometry", 34, PAPER, "bold")
    text(1146, 695, "Crate cross-sections at 3 s", 27, "#c6dbd8")
    width, depth, height = (crate[k]*1000 for k in ("width", "depth", "height"))
    scale = 246/width
    wall = scale*min(25., .055*min(width, depth, height))
    floor, rim = 907, 907-scale*height
    for branch, center, color, label in ((1, 1281, JADE, "Open crate"), (2, 1583, CORAL, "Hidden collider")):
        a, b = center-123, center+123
        if branch == 2:
            lo, hi = center-.45*width*scale, center+.45*width*scale
            d.rectangle((lo, rim, hi, floor), fill="#694338")
            # Hatch only the area inside the added collider.
            for u in np.arange(lo, hi+floor-rim, 17.):
                top, bottom = max(rim, rim+u-hi), min(floor, rim+u-lo)
                line((u-(top-rim), top), (u-(bottom-rim), bottom), "#c97149", 3)
        d.rectangle((a, floor-wall, b, floor), fill=PAPER)
        for left in (a, b-wall):
            d.rectangle((left, rim, left+wall, floor), fill=PAPER)
        x = center + scale*relative[-1, branch, 0]
        y = floor - scale*z[-1, branch]
        r = 35*scale
        d.ellipse((x-r, y-r, x+r, y+r), fill=color)
        text(center, 955, label, 26, PAPER, "bold", "mm")
        text(center, 1009, f"{z[-1, branch]:.2f} mm", 34, color, "bold", "mm")
    output.parent.mkdir(parents=True, exist_ok=True)
    im.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.source, args.output)
