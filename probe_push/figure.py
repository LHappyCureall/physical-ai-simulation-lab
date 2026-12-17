"""Render Experiment 02 from its two simulation archives, without Kit.

    python -m probe_push.figure runs/trial01
"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle

from .control import TARGETS
from .followup import ARMS, GROUPS


PAPER, INK, MUTED, LINE, TEAL = "#f8f7f1", "#192e2c", "#566866", "#cdd5ce", "#006b60"
METHODS = {
    "original": ("Original MLP", "Frozen network", "#df541e"),
    "wide": ("Wider MLP", "Broader training range", "#847499"),
    "guarded": ("Guarded MLP", "Fit if probe match is poor", "#475e7c"),
    "fit": ("Physics fit", "Fit every probe", TEAL),
}
COHORTS = {
    "ID": ("Original range", "Inside both training ranges"),
    "heavy": ("Heavy & rough", "Inside the wider range only"),
    "light": ("Light & slippery", "Outside both training ranges"),
}


def summarize(path):
    """Aggregate paired target attempts separately from block-level routing."""
    shape = (sum(GROUPS.values()), len(TARGETS), len(ARMS))
    with np.load(path, allow_pickle=False) as data:
        hit = data["hit"].reshape(shape)
        flags = data["flag"]
        if hit.dtype != bool or flags.dtype != bool or flags.shape != (shape[0],):
            raise ValueError(f"Unexpected hit or routing array in {path.name}")
        np.testing.assert_allclose(data["goals"].reshape(shape),
                                   np.broadcast_to(TARGETS[None, :, None], shape))
    groups = {}
    start = 0
    for name, n in GROUPS.items():
        rows = slice(start, start + n)
        counts = dict(zip(ARMS, hit[rows].sum(axis=(0, 1)).tolist()))
        groups[name] = (counts, int(flags[rows].sum()))
        start += n
    return groups


def draw(run):
    physx = summarize(run / "second_physx.npz")
    mujoco = summarize(run / "second_mujoco.npz")
    width, height = 1560, 854
    fig = Figure(figsize=(width / 100, height / 100), dpi=140, facecolor=PAPER)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    font = "Segoe UI" if any(f.name == "Segoe UI" for f in fontManager.ttflist) else "DejaVu Sans"

    def text(x, y, s, size, color=INK, bold=False, right=False):
        ax.text(x, y, s, va="center", ha="right" if right else "left",
                color=color, fontsize=size * .72, weight="bold" if bold else "normal",
                family=font)

    def rect(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, color=color, linewidth=0))

    left, right = 48, width - 48
    text(left, 39, "PROBE TO PUSH    /    EXPERIMENT 02", 19, TEAL, True)
    text(right, 39, "ISAAC SIM    /    PHYSX", 19, TEAL, True, True)
    text(left, 94, "Push accuracy as mass and friction change", 48, bold=True)
    text(left, 145, "One 300 ms probe per block, three targets. Hits require ≤20 mm error at 3 s "
         "and speed ≤10 mm/s over the final 100 ms.", 23, MUTED)
    rect(left, 182, right-left, 2, INK)

    text(left, 222, "PhysX hit rate", 29, bold=True)
    text(left, 256, "Hits / target pushes", 21, MUTED)
    centers = [325, 413, 501, 589]
    for key, y in zip(ARMS, centers):
        name, desc, color = METHODS[key]
        rect(left, y-23, 6, 50, color)
        text(left+20, y-12, name, 26, bold=True)
        text(left+20, y+18, desc, 20, MUTED)
    rect(left, 282, right-left, 1.5, LINE)
    rect(left, 640, right-left, 1.5, LINE)
    text(left, 675, "Fallback to physics", 23, bold=True)
    rect(left, 711, right-left, 2, INK)

    bar = 345
    for col, (key, n) in enumerate(GROUPS.items()):
        x = right - bar - (2 - col) * (bar + 52)
        title, note = COHORTS[key]
        text(x, 222, title, 29, bold=True)
        text(x, 256, note, 21, MUTED)
        hits, flagged = physx[key]
        trials = n * len(TARGETS)
        for arm, y in zip(ARMS, centers):
            rate = hits[arm] / trials
            text(x, y-10, f"{rate:.1%}", 29, bold=True)
            text(x+bar, y-10, f"{hits[arm]} / {trials}", 23, MUTED, right=True)
            rect(x, y+17, bar, 13, "#dfe4dc")
            rect(x, y+17, bar * rate, 13, METHODS[arm][2])
        text(x, 675, f"{flagged} of {n} blocks", 23, MUTED)

    light = physx["light"][0]
    total = GROUPS["light"] * len(TARGETS)
    text(left, 755, f"On light blocks, the guarded MLP hit {light['guarded']/total:.1%} of targets "
         f"versus {light['original']/total:.1%} for the original MLP.", 28, TEAL, True)
    diffs = [abs(physx[k][0][arm] - mujoco[k][0][arm]) for k in GROUPS for arm in ARMS]
    unit = "hit" if max(diffs) == 1 else "hits"
    text(left, 802, f"MuJoCo matched {diffs.count(0)} of {len(diffs)} PhysX hit counts, "
         f"with a maximum difference of {max(diffs)} {unit}.", 22, MUTED)
    fig.savefig(run / "results.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    draw(parser.parse_args().run)
