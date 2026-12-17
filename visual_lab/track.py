"""Decode only RTX pixels and calibration. The tracker never reads reference states."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from .vision import locate


def decode(cal,index):
    w,h=map(int,cal["size"])
    row,col=divmod(index,8)
    K,T=cal["K"].copy(),cal["T"].copy()
    K[:2,2]-=[col*w,row*h]
    T[:2,3]-=cal["offsets"][index]
    return np.s_[row*h:(row+1)*h,col*w:(col+1)*w],K,T


def track(source,out):
    out.mkdir(exist_ok=False,parents=True)
    with np.load(source/"calibration.npz") as f:
        cal=dict(f)
    cameras=[decode(cal,i) for i in range(64)]
    for split in (("confirm",) if (source/"confirm_000").exists() else ("train","val","test")):
        folders=sorted(source.glob(f"{split}_*"))
        vis=np.full((64*len(folders),121,4,4),np.nan,np.float32)
        for group,folder in enumerate(folders):
            for t in cal["ticks"]:
                rgb=np.array(Image.open(folder/f"rgb_{t:03d}.png"))
                depth=np.asarray(Image.open(folder/f"depth_{t:03d}.png"),dtype=np.float32)*.001
                for index,(tile,K,T) in enumerate(cameras):
                    vis[64*group+index,t]=locate(rgb[tile],depth[tile],K,T)
                    if group==0 and index==27 and t in (0,3,6,15,30,60,120):
                        np.savez_compressed(out/f"{split}_{t:03d}.npz",
                                            rgb=rgb[tile],depth=depth[tile],K=K,T=T,index=index,tick=t)
            print(folder.name,"done",flush=True)
        np.savez_compressed(out/f"{split}_tracks.npz",vision=vis,ticks=cal["ticks"],
                            source=(source/f"{split}.sha256").read_text().strip())
        print(split,"coverage",np.isfinite(vis[:,cal["ticks"],:,0]).mean(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    track(args.source,args.out)
