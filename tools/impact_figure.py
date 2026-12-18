"""Render the V13 error curves and event-window table for the GitHub report."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np


PAPER, INK, MUTED, RULE = "#faf9f3", "#123936", "#48635d", "#cdd7cd"
METHODS = {
    "nominal": ("Formula", "#816010", (0, (2, 2))),
    "smoothed": ("100 ms", "#af421c", (0, (6, 3))),
    "learned": ("Learned", "#006b5b", "-"),
    "projected": ("Repaired", "#913b82", (0, (6, 1.8, 1.4, 1.8))),
    "feedback": ("1 Hz", "#435a9a", "-"),
}
SPLITS = [("test", 4, 200), ("rapid", 4, 25), ("crowded", 6, 200)]


def _label(fig, x, y, value, size=12, color=INK, weight="normal", align="left"):
    fig.text(x, y, value, fontsize=size, color=color, weight=weight, ha=align, va="center")


def _line(fig, left, y, right, color=RULE, lw=1, style="-"):
    fig.add_artist(Line2D([left, right], [y, y], transform=fig.transFigure,
                          color=color, lw=lw, ls=style, solid_capstyle="round"))


def _plot_curves(fig, report):
    rows = report["methods"]
    time = np.arange(1, 1201) / 120
    _label(fig, .037, .793, "Four spheres, 25 ms reversals", 16, weight="bold")
    _label(fig, .472, .793, f"{report['worlds']} worlds", color=MUTED, align="right")
    main = fig.add_axes([.076, .443, .396, .253])
    detail = fig.add_axes([.076, .195, .396, .133])
    for index, (key, (name, color, style)) in enumerate(METHODS.items()):
        curve = np.asarray(rows[key]["curve_mm"])
        if curve.shape != time.shape or not np.isfinite(curve).all() or np.min(curve) < 0:
            raise ValueError(f"Invalid position errors in {key}")
        if key == "feedback":
            ax = detail
            _line(fig, .037, .365, .061, color, 2.6)
            _label(fig, .07, .365, "Learned model with noisy 1 Hz updates",
                   13.5, color=color, weight="bold")
            for second in range(0, 10, 2):
                ax.axvspan(second, second+1, color="#e7ebf3", alpha=.8, lw=0)
        else:
            ax = main
            left = .038 + .108*index
            _line(fig, left, .738, left+.023, color, 2.5, style)
            _label(fig, left+.031, .738, name, 11.7, color=color, weight="bold")
        ax.plot(time, curve, lw=2.5 if key == "learned" else 2.05, color=color,
                ls=style, solid_capstyle="round", zorder=3 if key == "learned" else 4)
    for ax in (main, detail):
        ax.set_facecolor(PAPER)
        ax.spines[:].set_visible(False)
        ax.set_xlim(0, 10)
        ax.set_xticks(np.arange(11))
        peak = max(np.max(line.get_ydata()) for line in ax.lines)
        ax.set_ylim(0, max(.01, peak*1.075))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4 if ax is main else 3, steps=[1, 2, 2.5, 5, 10]))
        ax.grid(axis="y", color=RULE, lw=.9)
        ax.tick_params(axis="both", colors=MUTED, labelsize=11, length=0, pad=7)
        ax.set_ylabel("Error (mm)", color=INK, labelpad=5, fontsize=11.5)
    main.set_xticklabels([f"{i} s" if i % 2 == 0 else "" for i in range(11)])
    detail.set_xlabel("Time from initial state (s)", color=INK, labelpad=6, fontsize=11.5)


def _table(fig, reports):
    left, right = .517, .964
    centers = [.631, .703, .779, .86, .933]
    _label(fig, left, .793, "Mean error in the next second (mm)", 16, weight="bold")
    _label(fig, left, .738, "Worlds", 11.4, MUTED)
    for x, (name, color, _) in zip(centers, METHODS.values()):
        _label(fig, x, .738, name, 11.1, color, "bold", "center")
    _line(fig, left, .707, right)
    for index, (split, bodies, interval) in enumerate(SPLITS):
        record = reports[split]
        y = .672 - .187*index
        _label(fig, left, y, f"{bodies} spheres    /    {interval} ms reversals", 12.7, weight="bold")
        _label(fig, right, y, f"{record['worlds']} worlds", 11.5, MUTED, align="right")
        fig.add_artist(Rectangle((.902, y-.134), .062, .101, transform=fig.transFigure,
                                 facecolor="#e7ebf3", edgecolor="none", zorder=0))
        for offset, (event, label) in enumerate([("chain", "Chain"), ("joint", "+ Flip")]):
            row = y-.058-.05*offset
            count = record.get("events", {}).get(event, {}).get("eligible_worlds")
            if count is not None:
                label += f"  ({count})"
            _label(fig, left, row, label, 11.3, MUTED)
            for x, key in zip(centers, METHODS):
                value = record["methods"][key]["events"].get(event)
                text = "—" if value is None else f"{value:.2f}"
                color = METHODS[key][1] if key == "feedback" else INK
                _label(fig, x, row, text, 12.1, color, align="center")
        if index < 2:
            _line(fig, left, y-.147, right)


def plot(root, output):
    reports = {key: json.loads((root/key/"scores.json").read_text(encoding="utf-8"))
               for key, _, _ in SPLITS}
    fig = plt.figure(figsize=(14.8, 8.55), facecolor=PAPER)
    try:
        _label(fig, .037, .932, "How fast do position forecasts drift?", 25, weight="bold")
        _label(fig, .964, .932, "V13    /    ISAAC SIM    /    120 Hz", 12, "#a63c15", "bold", "right")
        _label(fig, .037, .874, "Error measures the distance between predicted and recorded sphere centers. "
               "Only the 1 Hz model receives state updates.", 12.5, MUTED)
        _line(fig, .037, .838, .964)
        _plot_curves(fig, reports["rapid"])
        _table(fig, reports)
        _line(fig, .037, .112, .964)
        _label(fig, .037, .076, "The formula uses known restitution. The 100 ms model averages commands. "
               "The repaired estimate corrects overlaps in a nine-path ensemble.", 11.4)
        _label(fig, .037, .036, "“+ Flip” selects chains with a force reversal on a participating sphere in the preceding 250 ms. "
               "Full 1 s windows may overlap and are averaged per world.", 11.2, MUTED)
        fig.savefig(output, dpi=135, format="png")
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.root, args.output)
