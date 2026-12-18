"""Plot the V9 camera comparison and a cross-section from the first test scene.

python tools/scene_figure.py reference/scene/test reference/scene/reconstruction.png
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageColor, ImageDraw

if __package__:
    from .franka_video import font
else:
    from franka_video import font
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scene_lab.protocol import ORIGIN, PITCH, SHAPE
from scene_lab.surface import load_grid


PAPER, INK, MUTED, HAIR = "#f8f7f1", "#142f32", "#476361", "#ced9d4"
TEAL, ORANGE, SKY, VOID = "#007568", "#df6435", "#4168a5", "#e6ebe5"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cabinet(folder):
    """Resample the XYZ volumes along the cabinet's local X axis at local Y=0.

    The oracle locates the cut after fitting. Each column of the drawing
    takes the cell containing its sample point, with no gap filling.
    """
    spec = next(obj for obj in read(folder/"oracle.json") if obj["kind"] == "door")
    along = (np.arange(SHAPE[2])+.5-SHAPE[2]/2)*PITCH
    dx, dy = np.cos(spec["yaw"]), np.sin(spec["yaw"])
    xy = np.array(spec["xy"]) + along[:, None]*np.array([dx, dy])
    coords = np.floor((xy-ORIGIN[:2])/PITCH).astype(int)
    if (coords < 0).any() or (coords >= SHAPE[:2]).any():
        raise ValueError("The cabinet cut leaves the voxel grid")

    def cut(name):
        grid = load_grid(folder/"volumes.npz", name)
        return grid[coords[:, 0], coords[:, 1], :].T[::-1]

    truth, fitted = cut("truth"), cut("multi")
    # Index 0 = empty, 1 = excess, 2 = missed, 3 = correct occupancy.
    palette = np.array([ImageColor.getrgb(c) for c in (VOID, ORANGE, SKY, TEAL)], np.uint8)
    reference = palette[3*truth.astype(np.uint8)]
    overlay = palette[2*truth.astype(np.uint8)+fitted.astype(np.uint8)]
    return [Image.fromarray(a).resize((320, 320), Image.Resampling.NEAREST)
            for a in (reference, overlay)]


def render(root, output):
    main = read(root/"summary.json")
    diagnostic = read(root/"diagnostics.json")
    if diagnostic["split"] != "test" or len(diagnostic["scenes"]) != main["scenes"]:
        raise ValueError("Expected matched test summaries")
    ablation = diagnostic["summary"]["volume_iou"]
    local = diagnostic["summary"]["kind_iou"]
    for key in ("one", "multi"):
        np.testing.assert_allclose(main[key]["volume_iou"], ablation[key], atol=1e-10)
    folder = root/"test_00"
    with np.load(folder/"held.npz", allow_pickle=False) as held:
        rgb = Image.fromarray(held["rgb"][1])
        if rgb.size != (512, 320):
            raise ValueError("Unexpected held-out camera resolution")
    ref, fit = cabinet(folder)
    im = Image.new("RGB", (1600, 1060), PAPER)
    draw = ImageDraw.Draw(im)

    def text(x, y, label, size=26, color=INK, weight="body", anchor="lm"):
        draw.text((x, y), label, font=font(size, weight), fill=color, anchor=anchor)

    def line(x, y, x2, y2, color=HAIR, width=2):
        draw.line((x, y, x2, y2), fill=color, width=width)

    text(40, 54, "What does a closed door hide?", 53, INK, "bold")
    text(1560, 57, "V9   /   ISAAC SIM   /   RGB-D", 25, TEAL, "mono", "rm")
    text(42, 117, f"Seven views across {main['scenes']} test scenes yield "
         f"{main['multi']['held_iou']:.1%} held-out silhouette IoU and "
         f"{main['multi']['volume_iou']:.1%} volume IoU.", 32, MUTED)
    line(40, 158, 1560, 158, INK, 3)

    text(40, 201, "Held-out camera", 30, INK, "bold")
    text(552, 203, "TEST 00", 24, TEAL, "mono", "rm")
    text(590, 201, "Cabinet section", 30, INK, "bold")
    text(944, 201, "Seven-view fit", 30, INK, "bold")
    for x, tile in ((40, rgb), (590, ref), (944, fit)):
        im.paste(tile, (x, 235))
    text(1300, 262, "Occupancy", 29, INK, "bold")
    for i, (colour, label) in enumerate(((TEAL, "Solid"), (VOID, "Empty"),
                                         (ORANGE, "False solid"), (SKY, "Missed solid"))):
        y = 321+48*i
        draw.rectangle((1300, y-12, 1324, y+12), fill=colour)
        text(1342, y, label, 26)
    text(1300, 528, f"{1000*PITCH:.0f} mm voxels", 25, MUTED, "mono")
    text(40, 601, "The teal cabinet is closed. A vertical cut through its centre reveals two empty compartments.", 28, INK)
    text(40, 644, "The reconstruction fills most of both spaces because the cameras cannot see inside.", 28, INK)
    line(40, 688, 1560, 688)
    line(806, 721, 806, 1018)

    def bars(left, heading, labels):
        text(left, 742, heading, 30, INK, "bold")
        for i, (name, value, fill) in enumerate(labels):
            y = 817+59*i
            text(left, y, name, 27)
            x = left+280
            draw.rectangle((x, y-11, x+320, y+11), fill=VOID)
            draw.rectangle((x, y-11, x+round(320*value), y+11), fill=fill)
            text(left+718, y, f"{value:.1%}", 28, INK, "bold", "rm")

    bars(40, "Mean volume IoU by camera set", [
        ("One oblique", ablation["one"], MUTED),
        ("Overhead only", ablation["overhead"], MUTED),
        ("Six oblique", ablation["oblique6"], TEAL),
        ("Six + overhead", ablation["multi"], TEAL),
    ])
    bars(844, "Local volume IoU with seven views", [
        ("Closed cabinet", local["door"], ORANGE),
        ("Drawer", local["drawer"], ORANGE),
        ("Open bin", local["container"], TEAL),
        ("Push tool", local["tool"], TEAL),
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    im.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.root, args.output)
