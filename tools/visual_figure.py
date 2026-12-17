"""Draw the confirmation-cohort visual forecasting comparison from archived scores."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


INK, MUTED, TEAL, BLUE, BRICK = "#183434", "#516767", "#007465", "#3f65a5", "#c34e22"
GRID = "#dce6e5"
METRIC = "after_chain_mm"


def chart(root):
    def read(name):
        return json.loads((root / "confirm" / f"{name}.json").read_text(encoding="utf8"))

    comparison, summary, feedback = map(read, ("comparison", "summary", "feedback"))
    means = {k: v[METRIC] for k, v in comparison["means"].items()}
    n, total = comparison["chain_worlds"], comparison["worlds"]
    if (n, total) != (summary["events"]["after_chain"]["worlds"], summary["worlds"]):
        raise ValueError("Inconsistent cohort counts")
    for source, keys in [(summary, ("prior", "open_loop", "corrected")),
                         (feedback, ("blind", "half_second"))]:
        for k in keys:
            if abs(source[k][METRIC] - means[k]) > 1e-7:
                raise ValueError(f"Score mismatch for {k}")

    fig = plt.figure(figsize=(14, 5.65), dpi=150, facecolor="white")
    fig.text(.035, .898, "Position error after a collision chain", fontsize=22, weight="bold", color=INK)
    fig.text(.035, .824, f"Confirmation cohort  ·  {n} of {total} new worlds had a chain. "
             "Each qualifying world has equal weight. Lower is better.", fontsize=11.5, color=MUTED)
    fig.add_artist(Line2D([.489, .489], [.21, .748], transform=fig.transFigure, color=GRID))

    def panel(left, width, title, subtitle, rows, ticks, decimals):
        fig.text(left, .72, title, fontsize=14.5, weight="bold", color=INK)
        fig.text(left, .666, subtitle, fontsize=10.5, color=MUTED)
        axis_left = left + width
        ax = fig.add_axes([axis_left, .305, (.462 if left < .49 else .962)-axis_left, .32])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=.85)
        ax.set_xlim(0, ticks[-1])
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", colors=MUTED, labelsize=9.5, length=0, pad=5)
        ax.set_xlabel("Mean position error (mm)", color=MUTED, fontsize=10, labelpad=5)
        ax.set_ylim(len(rows)-.50, -.50)
        ax.set_yticks([])
        for j, (label, key, color) in enumerate(rows):
            value = means[key]
            ax.barh(j, value, height=.47, color=color)
            if " Hz " in label:
                rate, label = label.split(" Hz ")
                ax.text(-.47, j, rate+" Hz", transform=ax.get_yaxis_transform(),
                        color=MUTED, ha="right", va="center", fontsize=10.5)
            ax.text(-.035, j, label, transform=ax.get_yaxis_transform(),
                    color=INK, ha="right", va="center", fontsize=10.5)
            ax.annotate(f"{value:.{decimals}f}", (value, j), xytext=(5, 0),
                        textcoords="offset points", va="center", color=INK, weight="bold", fontsize=10.5)

    panel(.035, .141, "A    No further observations", "Four initial RGB-D frames and known material properties.",
          [("Single-step training", "prior", BLUE), ("Multi-step training", "open_loop", BLUE),
           ("16-rollout median", "median", TEAL)], [0, 30, 60, 90, 120, 150], 1)
    panel(.519, .189, "B    Periodic visual feedback", "Each forecast is scored before the next camera update.",
          [("2 Hz Known materials", "half_second", BRICK), ("10 Hz Free flight", "free_flight", BLUE),
           ("10 Hz Known materials", "corrected", TEAL), ("10 Hz Inferred materials", "blind", TEAL)],
          list(range(7)), 2)

    fig.add_artist(Line2D([.035, .962], [.158, .158], transform=fig.transFigure, color=GRID))
    fig.text(.035, .099, "Paired reductions in mean error", fontsize=10.5, weight="bold", color=INK)
    fig.text(.035, .05, "95% bootstrap intervals by world", fontsize=10, color=MUTED)
    for x, label, key in ((.33, "Median vs. multi-step", "median_minus_open_loop"),
                          (.664, "Known materials vs. free flight at 10 Hz", "corrected_minus_free_flight")):
        pair = comparison["paired"][key][METRIC]
        hi, lo = [-v for v in pair["ci95_mm"]]
        fig.text(x, .099, label, fontsize=10.5, color=INK)
        fig.text(x, .05, f"{-pair['delta_mm']:.2f} mm  [{lo:.2f}, {hi:.2f}]", color=TEAL,
                 weight="bold", fontsize=11)
    fig.savefig(root / "results.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1]/"reference/visual")
    chart(parser.parse_args().root)
