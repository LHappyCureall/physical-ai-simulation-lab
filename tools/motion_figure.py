"""Observed views and measured response of the first matched test group."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def render(root, dest):
    report = json.loads((root/"score.json").read_text())
    group = {r["truth"]: r for r in report["rows"] if r["group"] == 0}
    data = np.load(root/"replay.npz")["markers"]*1000
    ink, grey, red, teal = "#132f39", "#435d68", "#ab471e", "#007b6a"
    fig = plt.figure(figsize=(13.2, 7.95), facecolor="#fbfaf5")
    fig.text(.04, .938, "One closed panel, three hidden mechanisms", fontsize=23,
             weight="bold", color=ink)
    fig.text(.04, .897, "Each panel starts with the same visible geometry. The camera sees the response to a 200 ms pull.",
             color=grey, fontsize=12)
    styles = [(0, "Reference", "#8ca1ae", 6.2, "-"), (3, "Joint only, 1.1 kg", red, 2.2, "--"),
              (4, "Joint + estimated mass", teal, 2.1, "-")]
    for col, (label, title) in enumerate([("slide", "Slider"), ("left", "Left hinge"), ("right", "Right hinge")]):
        row = group[label]
        tag = row["id"]
        left = .04 + .311*col
        fig.text(left, .833, title, weight="bold", color=ink, fontsize=15)
        fig.text(left+.291, .835, f"Case {tag}", color=grey, fontsize=11, ha="right")
        image = fig.add_axes([left, .485, .291, .33])
        image.imshow(np.load(root/"inputs"/f"{tag}.npz")["rgb"][-1])
        image.axis("off")
        ax = fig.add_axes([left, .139, .291, .222])
        ax.set_facecolor("#eff2ed")
        pts = data[int(tag)]
        ax.plot(*pts[0, 0].T, color=grey, lw=1.3, ls=":")
        for variant, _, color, width, ls in styles:
            tracks = pts[variant]
            for j in range(2):
                ax.plot(*tracks[:, j].T, color=color, lw=width*.72, ls=ls, alpha=.83)
            ax.plot(*tracks[-1].T, color=color, lw=width, ls=ls, solid_capstyle="round")
            ax.scatter(*tracks[-1].T, color=color, s=13*width, zorder=6+variant)
        ax.set(xlim=(-411, 411), ylim=(-350, 28), xticks=[], yticks=[])
        ax.set_aspect("equal", adjustable="box")
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.text(left, .099, f"Mean error   {row['active_mm']:.2f} mm  →  {row['identified_mm']:.2f} mm",
                 color=ink, weight="bold", fontsize=11)
    fig.text(.04, .409, "New force  /  Top view at 600 ms", weight="bold", fontsize=13, color=ink)
    handles = [Line2D([0], [0], color=c, lw=w, ls=ls, label=label)
               for _, label, c, w, ls in styles]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.965,.415), ncol=3,
               frameon=False, labelcolor=ink, fontsize=10.4, columnspacing=1.7)
    fig.text(.04, .038, "Lines join the two markers. Curves trace their paths. Errors average 72 PhysX steps on each panel.",
             color=grey, fontsize=11)
    fig.savefig(dest, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    render(args.root, args.output)
