"""NumPy-only audit of V5/V6 records, seeds, RGB-D samples and paired metrics."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from .physx import sample
from .score import score,measures,_compare,_require,TICKS
from .spec import MATERIALS
from .vision import locate


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def archive(file):
    with np.load(file,allow_pickle=False) as f:
        return dict(f)


def check_data(root,split,size,seed):
    source=root/"data"/f"{split}.npz"
    meta=read_json(root/"data/manifest.json")["files"][source.name]
    _require(meta["seed"]==seed and meta["rows"]==size and sha(source)==meta["sha256"],"Data mismatch")
    data=archive(source)
    s,a,c=data["state"],data["attrs"],data["contact"]
    init,attr=sample(seed,size)
    np.testing.assert_allclose(s[:,0],init,rtol=0,atol=2e-6)
    np.testing.assert_array_equal(a,attr)
    _require(s.shape==(size,121,4,6) and np.isfinite(s).all(),"Truncated states")
    _require(c.shape==(size,120,4,4) and (c>=0).all() and np.array_equal(c,c.transpose(0,1,3,2)),
             "Invalid impulses")
    track=archive(root/"tracks"/f"{split}_tracks.npz")
    _require(track["source"].item()==sha(source),"Tracks from another run")
    np.testing.assert_array_equal(track["ticks"],TICKS)
    v=track["vision"]
    _require(v.shape==((64 if split=="val" else 128),121,4,4),"Wrong number of cameras")
    _require(np.isnan(np.delete(v,TICKS,axis=1)).all(),"Unexpected observation time")
    for tick in (0,3,6,15,30,60,120):
        f=archive(root/"tracks"/f"{split}_{tick:03d}.npz")
        observed=locate(f["rgb"],f["depth"],f["K"],f["T"])
        np.testing.assert_allclose(observed,v[int(f["index"]),tick],rtol=0,atol=2e-6)
    return dict(**data,vision=v)


def check_launch(root):
    f=archive(root/"launch.npz")
    meta=read_json(root/"launch.json")
    last=int(np.flatnonzero(f["paddle"]>1e-7)[-1])+1
    _require(last==meta["last_contact_frame"] and f["paddle"].sum()>.001,"Expected a Panda impact")
    _require(np.isfinite(f["q"]).all() and f["q"].shape==(len(f["state"]),9),"Joint samples missing")
    np.testing.assert_allclose(f["paddle_by_body"].sum(1),f["paddle"],atol=1e-7)
    np.testing.assert_allclose(f["contact"].sum(0),meta["pair_Ns"],atol=1e-6)
    for i,t in enumerate(f["camera_index"]):
        det=locate(f["rgb"][i],f["depth"][i],f["K"],f["T"])
        det[:,:2]-=meta["center_world_xy"]
        np.testing.assert_allclose(det,f["vision"][t],atol=2e-6,rtol=0)
    start=last-2
    vis=np.full((1,121,4,4),np.nan,np.float32)
    vis[:,TICKS]=f["vision"][start+TICKS]
    return dict(state=f["state"][None,start:start+121],attrs=f["attrs"][None],vision=vis,
                contact=f["contact"][None,start:start+120])


def check_predictions(root,raw):
    r=archive(root/"predictions.npz")
    for k,v in raw.items():
        np.testing.assert_allclose(r[k],v,atol=1e-6,rtol=0,equal_nan=True)
    summary=score(r)
    _compare(summary,read_json(root/"summary.json"))
    extra=archive(root/"centres.npz")
    comp=measures(r,extra)
    _compare(comp,read_json(root/"comparison.json"))
    # At the slower cadence no correction can affect frames through sample 18.
    np.testing.assert_allclose(r["half_second"][:,4:19],r["open_loop"][:,4:19],atol=1e-5)
    p=r["probabilities"]
    _require(p.shape==(len(r["state"]),42,4,3) and (p>=0).all(),"Material probabilities")
    np.testing.assert_allclose(p.sum(-1),1.,atol=1e-6)
    target=np.abs(r["attrs"][:,:,None,3:]-MATERIALS).sum(-1).argmin(-1)
    feedback=read_json(root/"feedback.json")
    for key in ("uniform","blind","half_second"):
        stats=score(dict(r,corrected=r[key],open_loop=r[key]))["corrected"]
        _compare(stats,feedback[key])
    for i,t in enumerate(TICKS):
        if t in (3,30,60,120):
            _compare(float((p[:,i-1].argmax(-1)==target).mean()),feedback["material_accuracy"][str(t)])
    print(f'{root.name}: {summary["worlds"]} worlds, {comp["chain_worlds"]} ordered chains '
          f'(worlds), {summary["vision"]["visible"]} detections. All scores verified.')


def verify(root):
    models=root/"models"
    for name in ("history","observer","material","unroll"):
        log=read_json(models/f"{name}.json")
        metric=dict(history="val_mm",observer="val_mps",material="val_ce",unroll="criterion")[name]
        _require(log["best"]==min(log["history"],key=lambda r:r[metric]),"Checkpoint selection")
        if "manifest" in log["config"]:
            _require(sha(root/"data/manifest.json")==log["config"]["manifest"],"Source manifest")
    cfg=read_json(models/"unroll.json")["config"]
    _require(sha(models/"best.npz")==cfg["source"] and sha(models/"observer.npz")==cfg["observer"],
             "Different base models used for tuning")
    for split,size,seed in (("train",1536,2026121850),("val",128,2026121851),
                           ("test",128,2026121852),("confirm",128,2026121853)):
        raw=check_data(root/"fresh" if split=="confirm" else root,split,size,seed)
        if split in ("test","confirm"):
            check_predictions(root/split,raw)
    check_predictions(root/"franka",check_launch(root/"franka"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    verify(parser.parse_args().root)
