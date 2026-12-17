"""Plot the validation history and the entire held-out error curve."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def chart(root):
    ink, muted, teal, brick, blue = "#183434","#516767","#007465","#c34e22","#3f65a5"
    fig, ax = plt.subplots(1,3,figsize=(13.5,4.6),dpi=140,gridspec_kw=dict(width_ratios=[1.,.82,1.65]))
    fig.subplots_adjust(left=.055,right=.985,bottom=.19,top=.715,wspace=.3)
    fig.text(.035,.89,"What happens after the first second?",fontsize=21,weight="bold",color=ink)
    fig.text(.035,.815,"Training uses 2–4 objects. The forecasts receive only initial state, attributes and scheduled impulses.",
             fontsize=11,color=muted)
    for a in ax:
        a.spines[:].set_visible(False)
        a.grid(axis="y",color="#dce6e5")
        a.tick_params(colors=muted,length=0,pad=6,labelsize=9)
        a.set_axisbelow(True)
    for a,file,title in zip(ax,("learning","unroll"),("Edge training","Multi-step training")):
        log=json.loads((root/f"{file}.json").read_text())
        x,y = np.array([[r["step"],r["val_ade90_mm"]] for r in log["history"]]).T
        a.plot(x/1000,y,color=teal,lw=1.7)
        i = np.argmin(y)
        a.scatter(x[i]/1000,y[i],zorder=3,color=brick,edgecolor="white",s=70)
        a.set_ylim(18,25)
        a.set_xlabel("Updates (thousands)",color=muted)
        a.set_title(title,loc="left",fontsize=12,weight="bold",color=ink,pad=9)
    ax[0].set_ylabel("Validation ADE, 3 s (mm)",color=muted)
    a=ax[-1]
    for n,color in ((4,teal),(6,blue),(8,brick)):
        with np.load(root/f"replay_{n}.npz") as data:
            for key,style in (("predicted","-"),("baseline","--")):
                error=np.linalg.norm(data[key][...,:2]-data["state"][...,:2],axis=-1).mean(axis=(0,2))*1000
                a.plot(np.arange(181)/30,error,style,color=color,lw=2 if style=="-" else 1.2,
                       alpha=1 if style=="-" else .6,label=f"{n} objects" if style=="-" else None)
    a.set_title("Open-loop test error",loc="left",fontsize=12,weight="bold",color=ink,pad=9)
    a.set_ylabel("Mean position error (mm)",color=muted)
    a.set_xlabel("Prediction horizon (s)",color=muted)
    a.set_xlim(0,6)
    a.set_ylim(bottom=0)
    a.legend(loc="upper left",fontsize=9,frameon=False)
    fig.text(.04,.022,"Orange dots mark the best validation checkpoints.",fontsize=10,color=muted)
    fig.text(.555,.022,"Solid lines show the model. Dashed lines omit pair contacts.",fontsize=10,color=muted)
    fig.savefig(root/"forecast.png")
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    chart(parser.parse_args().root)
