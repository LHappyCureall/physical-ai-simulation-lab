"""Point forecasts under initial measurement uncertainty, with an equal-rate control."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn

from .evaluate import predict
from .dynamics import ballistic,forecast
from .train import load_model
from .observer import load_observer
from .score import event_masks,_paired,_compare,HISTORY


class FreeFlight(nn.Module):
    """Keep the same state encoder and observation schedule but remove all impacts."""
    def forward(self,state,attrs):
        return ballistic(state)


@torch.no_grad()
def ensemble(vision,attrs,encoder,networks):
    """16 trajectories. Reduce centre positions by a smoothed geometric median."""
    gen=torch.Generator().manual_seed(671)
    b=len(vision)
    initial=vision[:,:4]
    # Four noise samples and their antithetic partners. Disc yaw is unobserved.
    noise=torch.randn((4,b,4,4,4),generator=gen)*initial.new_tensor([.0002,.0002,.004,0.])
    noise[...,2]*=attrs[:,None,:,0]
    history=(initial[None]+torch.cat((noise,-noise))).flatten(0,1)
    props=attrs.repeat(8,1,1)
    t=torch.arange(4).expand(len(history),4)
    start=encoder(history,props,t)
    particles=torch.cat([forecast(net,start,props,117)[:,1:,:,:2] for net in networks])
    paths=particles.reshape(-1,b,117,4,2)
    point=paths.mean(0)
    for _ in range(10):
        weights=((paths-point).square().sum(-1,keepdim=True)+1e-8).rsqrt()
        point=(weights*paths).sum(0)/weights.sum(0)
    spread=(paths-point).norm(dim=-1).mean(0)
    return point.numpy(),spread.numpy()


def measures(record,extras):
    truth=record["state"][:,HISTORY:,:,:2].astype(float)
    chain=event_masks(record["contact"])[2][:,HISTORY:]
    keep=chain.any(1)
    result={}
    for key in ("prior","open_loop","median","free_flight","corrected","blind","uniform","half_second"):
        xy=extras[key] if key in ("median","free_flight") else record[key][:,HISTORY:,:,:2]
        if xy.shape!=truth.shape or not np.isfinite(xy).all():
            raise ValueError("Missing predictions")
        err=np.linalg.norm(xy-truth,axis=-1).mean(2)*1000
        result[key]=dict(ade_mm=err.mean(1),after_chain_mm=(err[keep]*chain[keep]).sum(1)/chain[keep].sum(1),
                         final_mm=err[:,-1])
    means={k:{m:float(v.mean()) if len(v) else None for m,v in vals.items()} for k,vals in result.items()}
    paired={}
    for new,old in [("median","prior"),("median","open_loop"),("corrected","free_flight"),
                    ("corrected","half_second"),("blind","uniform")]:
        paired[f"{new}_minus_{old}"]={m:_paired(result[new][m]-result[old][m]) for m in result[new]}
    return dict(worlds=len(truth),chain_worlds=int(keep.sum()),means=means,paired=paired)


def compute(record,models):
    v=torch.from_numpy(record["vision"])
    attrs=torch.from_numpy(record["attrs"])
    eye=load_observer(models/"observer.npz")
    nets=[load_model(models/file) for file in ("best.npz","tuned.npz")]
    point,spread=ensemble(v,attrs,eye,nets)
    control=predict(v,FreeFlight(),eye,attrs,period=3)
    return dict(median=point,spread=spread,free_flight=control[:,4:,:,:2])


def run(root,models=None,check=False):
    with np.load(root/"predictions.npz",allow_pickle=False) as f:
        record=dict(f)
    if not check:
        extra=compute(record,models)
        np.savez_compressed(root/"centres.npz",**extra)
        summary=measures(record,extra)
        (root/"comparison.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    else:
        with np.load(root/"centres.npz",allow_pickle=False) as f:
            extra=dict(f)
        if models:
            for key,values in compute(record,models).items():
                np.testing.assert_allclose(values,extra[key],rtol=1e-5,atol=1e-5)
        summary=measures(record,extra)
        _compare(summary,json.loads((root/"comparison.json").read_text()))
    print(root,summary["chain_worlds"],summary["means"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--models",type=Path)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if not args.check and not args.models:
        parser.error("Generation requires --models")
    torch.set_num_threads(1)
    run(args.root,args.models,args.check)
