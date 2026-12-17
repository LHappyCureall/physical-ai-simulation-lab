"""Generate matched-case figures and a flat CSV for both sensor settings."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rows(root):
    plans = []
    for folder in (root/"initial", root):
        plan = json.loads((folder/"plan.json").read_text())
        passes = plan.pop("renders", 3)
        plans.append(plan)
        for i, (_, _, mass, mu) in enumerate(plan["cases"]):
            for policy in ("prior", "adaptive"):
                episode = folder/f"{i:02d}_{policy}"
                result = json.loads((episode/"result.json").read_text())
                fit = result["fit"] or {}
                # Score moving probe frames only. Endpoint and static frames are
                # easier, and constitute the majority of logged observations.
                with np.load(episode/"stroke0/trace.npz") as trace:
                    v, s = trace["vision"], trace["state"]
                ticks = np.rint(240*v[:,0]).astype(int)
                moving = (s[ticks,7] > .1) & np.isfinite(v[:,1])
                current = ticks[moving]
                previous = np.roll(ticks,1)[moving]
                def rms(steps):
                    return float(1000*np.sqrt(np.mean((v[moving,1]-s[steps,0])**2)))
                yield dict(renders=passes, case=f"{i:02d}", policy=policy, mass_kg=mass,
                           mu=mu, estimated_kg=fit.get("mass_kg"), estimated_mu=fit.get("mu"),
                           moving_frames=len(current), current_rms_mm=rms(current),
                           previous_rms_mm=rms(previous), strokes=len(result["actions"]),
                           x_error_mm=result["error_mm"][0], y_error_mm=result["error_mm"][1],
                           success=int(result["success"]), abort=result["reason"])
    if plans[0] != plans[1]:
        raise ValueError("The two sensor runs must share a protocol and calibration")


def plot(table, output):
    ink, muted, wash, orange, teal = "#172f31", "#506765", "#e2f2eb", "#c34e22", "#007465"
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.15), dpi=154)
    fig.subplots_adjust(left=.07,bottom=.195,right=.98,top=.73,wspace=.21)
    fig.text(.041,.905,"How camera timing changes the landing point",fontsize=20,
             weight="bold",color=ink)
    fig.text(.041,.837,"Same 12 sliders and planner in both runs. Each line joins two policies on one slider.",
             fontsize=11,color=muted)
    for ax, passes in zip(axes, sorted({r["renders"] for r in table})):
        data = [r for r in table if r["renders"] == passes]
        ax.axhspan(-12, 12, facecolor=wash, zorder=0)
        ax.axhline(0,color="#7ca69a",lw=.9)
        idx = np.arange(len(data)//2)
        for j in idx:
            a,b = data[2*j:2*j+2]
            ax.plot([j,j], [a["x_error_mm"],b["x_error_mm"]],lw=1.3,color="#99a8a7",zorder=2)
        for label,color,shape in [("prior",orange,"o"),("adaptive",teal,"D")]:
            values = [r["x_error_mm"] for r in data if r["policy"]==label]
            ax.scatter(idx,values,color=color,edgecolor="white",marker=shape,
                       linewidth=.65,s=53,label=label.title(),zorder=3)
        ax.set_title(f"{passes} render passes per observation", loc="left", pad=10,
                     color=ink, fontsize=12,weight="bold")
        ax.set_xticks(idx,[r["case"] for r in data[::2]])
        ax.set_ylim(min(-65,min(r["x_error_mm"] for r in table)-5),
                    max(38,max(r["x_error_mm"] for r in table)+6))
        ax.set_xlim(-.6,len(idx)-.4)
        ax.tick_params(colors=muted,labelsize=9,length=0,pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color="#b5c5c2",lw=.5,alpha=.55)
        ax.set_axisbelow(True)
        ax.set_xlabel("Slider ID",color=muted,fontsize=10)
    axes[0].set_ylabel("Signed X error (mm)",color=ink,fontsize=10)
    axes[0].legend(loc="lower left",bbox_to_anchor=(-.05,-.355),frameon=False,ncol=2,
                   labelcolor=ink,handletextpad=.3,columnspacing=1.2)
    fig.text(.32,.033,"Green band = ±12 mm along X. Success also requires lateral accuracy, contact and rest.",
             fontsize=9.7,color=muted)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    records = list(rows(args.root))
    with (args.root/"paired.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    plot(records,args.root/"paired.png")
