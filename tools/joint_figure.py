"""Draw held-out V12 forecasts and the largest choice error under reversals."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, RED, TEAL, BLUE, BG = "#163530", "#b44626", "#087860", "#486ca8", "#faf9f4"


def plot(root, path):
    standard, shift = [json.loads((root/s/"scores.json").read_text()) for s in ("test", "shift")]
    row = max(shift["panels"], key=lambda r: r["learned"]["regret_mm"])
    i = int(row["id"])
    a, b = row["learned"]["choice"], row["best"]
    with np.load(root/"evaluation/shift.npz") as raw:
        actual = raw["xy"][i, a, 5:]
    with np.load(root/"shift/predictions.npz") as pred:
        future = pred["learned"][i, a]
    from joint_lab.protocol import sample
    yaw = sample("shift")[0][i]["yaw"]
    time = np.arange(1, 41)*.05
    fig, (ax, other) = plt.subplots(1, 2, figsize=(13.8, 5.6))
    fig.set_facecolor(BG)
    fig.subplots_adjust(.068, .22, .963, .705, wspace=.245)
    fig.text(.045,.9,"Two seconds beyond the probe",color=INK,fontsize=23,weight="bold")
    fig.text(.045,.832,"The model sees five observations and the proposed force sequence. No later measurements correct the forecast.",
             fontsize=12.3,color=INK)
    for panel in (ax, other):
        panel.set_facecolor(BG)
        panel.set_xlim(0,2)
        panel.set_xticks([0,.5,1,1.5,2])
        panel.tick_params(axis="both", colors=INK, labelsize=10, length=0, pad=7)
        panel.grid(axis="y",color="#d2d9d3")
        panel.spines[:].set_visible(False)
        panel.set_xlabel("Time after probe (s)", labelpad=7, color=INK)
    ax.set_title("Mean marker error  /  96 new panels",color=INK,loc="left",fontsize=14,pad=12,weight="bold")
    ax.set_ylabel("Distance (mm)",color=INK)
    ax.set_ylim(0, 82)
    for key,label,color,style in (("v11","V11",RED,"--"), ("gru","GRU",BLUE,":"),
                                   ("learned","V12 structured",TEAL,"-")):
        y = standard["methods"][key]["horizon_mm"]
        ax.plot(time,y,style,color=color,lw=2.7,label=label)
    ax.legend(frameon=False,loc="upper left",fontsize=10,ncol=3,handlelength=1.5,columnspacing=1)
    other.set_title(f"Reversal case {i:03}  /  Plan {chr(65+a)}",color=INK,loc="left",fontsize=14,
                    pad=12,weight="bold")
    other.set_ylabel("Panel rotation (degrees)",color=INK)
    for p,label,color,style in ((actual,"PhysX",INK,"-"),(future,"V12 structured",TEAL,"--")):
        v = p[:,1]-p[:,0]
        angles = np.degrees(np.unwrap(np.arctan2(v[:,1],v[:,0]))-yaw)
        other.plot(time, angles, style, lw=2.7, color=color, label=label)
    other.legend(frameon=False,loc="upper left",ncol=2,fontsize=10)
    other.set_ylim(-125,60)
    lg = standard["methods"]["learned"]
    fig.text(.068,.05,f"V12 averaged {lg['ade_mm']:.2f} mm over all 768 standard plans.",color=TEAL,weight="bold",fontsize=11)
    fig.text(.565,.05,f"Plan {chr(65+a)} missed by {row['cost_mm'][a]:.1f} mm. Plan {chr(65+b)} missed by {row['cost_mm'][b]:.1f} mm.",
             color=RED,weight="bold",fontsize=11)
    fig.savefig(path,dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("output",type=Path)
    args = ap.parse_args()
    plot(args.root,args.output)
