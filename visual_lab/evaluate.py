"""Score causal forecasts. Scoring labels and launch impulses stay outside predict()."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from .material import load_belief,labels,LIBRARY
from .observer import load_observer,visual_data
from .score import TICKS,score
from .train import load_model
from .spec import FRAMES


def robot(source):
    """Crop to a launch window. The last paddle contact ends at local sample 2."""
    with np.load(source) as d:
        last=int(np.flatnonzero(d["paddle"]>1e-7)[-1])+1
        k=last-2
        if k<0 or len(d["state"])-k<121:
            raise ValueError("Need 121 samples around release")
        vis=np.full((1,121,4,4),np.nan,np.float32)
        vis[0,TICKS]=d["vision"][k+TICKS]
        arrays=(vis,d["state"][None,k:k+121],d["attrs"][None],d["contact"][None,k:k+120])
        return tuple(torch.tensor(x,dtype=torch.float32) for x in arrays)


@torch.no_grad()
def predict(vision,net,encoder,attrs=None,belief=None,period=0):
    """Only observed RGB-D tracks are accessible. Optional geometry-only material inference."""
    b=len(vision)
    if period%3 or period<0:
        raise ValueError("Update interval must be zero or a multiple of 3")
    if attrs is None and belief is None:
        raise ValueError("Need known properties or the motion classifier")
    def observe(idx):
        ticks=TICKS[idx-3:idx+1]
        props=attrs
        if props is None:
            # Truncation makes this invariant to all later observations.
            props=belief.properties(vision[:,TICKS[:idx+1],:,:2])[0][:,-1]
        history=vision[:,ticks]
        times=torch.as_tensor(ticks).expand(b,-1)
        return encoder(history,props,times),props
    x,props=observe(3)
    # Only poses are defined during warm-up. These frames are unscored.
    pred=x.new_zeros((b,121,4,6))
    pred[:,:3,:,:2]=vision[:,:3,:,:2]
    pred[:,:3,:,4]=vision[:,:3,:,2]
    pred[:,3]=x
    net.eval()
    for t in range(4,FRAMES+1):
        x=net(x,props)
        pred[:,t]=x
        # The current prediction is immutable before assimilation.
        if period and (t-3)%period==0 and t<FRAMES:
            x,props=observe(t//3+2)
    return pred.numpy()


def evaluate(inputs,models,out,check=False):
    v,s,a,c=inputs
    prior=load_model(models/"best.npz")
    tuned=load_model(models/"tuned.npz")
    eye=load_observer(models/"observer.npz")
    belief=load_belief(models/"material.npz")
    forecasts=dict(prior=predict(v,prior,eye,a),open_loop=predict(v,tuned,eye,a),
                   corrected=predict(v,tuned,eye,a,period=3),
                   half_second=predict(v,tuned,eye,a,period=15),
                   blind=predict(v,tuned,eye,belief=belief,period=3))
    mean=a.clone()
    mean[...,3:]=LIBRARY.mean(0)
    forecasts["uniform"]=predict(v,tuned,eye,mean,period=3)
    with torch.no_grad():
        probs=belief.properties(v[:,TICKS,:,:2])[1].numpy()
    record=dict(state=s.numpy(),attrs=a.numpy(),vision=v.numpy(),contact=c.numpy(),
                probabilities=probs,**forecasts)
    summary=score(record)
    scores={}
    for name in ("half_second","blind","uniform"):
        # These variants change the initial belief or update interval.
        extra=score(dict(record,corrected=record[name],open_loop=record[name]))
        scores[name]=extra["corrected"]
    true=labels(a).numpy()
    scores["material_accuracy"]={str(t):float((probs[:,i-1].argmax(-1)==true).mean())
                                 for i,t in enumerate(TICKS) if t in (3,30,60,120)}
    scores["most_common_fraction"]=float(np.bincount(true.ravel()).max()/true.size)
    if not check:
        out.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(out/"predictions.npz",**record)
        for key,obj in (("summary",summary),("feedback",scores)):
            (out/f"{key}.json").write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    else:
        with np.load(out/"predictions.npz") as old:
            for name,values in record.items():
                np.testing.assert_allclose(old[name],values,rtol=1e-5,atol=1e-5,equal_nan=True)
        if json.loads((out/"feedback.json").read_text())!=scores:
            raise ValueError("Feedback metric mismatch")
    print(out)
    for name,r in [(k,summary[k]) for k in ("prior","open_loop","corrected")]+list(scores.items())[:3]:
        print(name, {k:round(r[k],3) if r[k] is not None else None
              for k in ("ade_mm","after_chain_mm","after_two_mm","fde_120_mm")},flush=True)
    print(scores["material_accuracy"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("tracks",type=Path)
    p.add_argument("models",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--robot",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    split="confirm" if (args.data/"confirm.npz").is_file() else "test"
    evaluate(visual_data(args.data,args.tracks,split),args.models,args.out/split,args.check)
    if args.robot:
        evaluate(robot(args.robot),args.models,args.out/"franka",args.check)
