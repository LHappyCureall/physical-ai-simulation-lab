"""Fit visual bridging on historical recordings. Score genuine occlusions only."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import rebuild as r
from .axes_fit import strokes,records


def examples(name,files,net=None,root=None):
    rows = []
    for meta,z in records(name,files,root):
        for k,cmd,start,p,frames in strokes(meta,z):
            track = r.Tracker(np.zeros((2,3,2)) if net is None else net)
            for frame,(tick,y,_,t) in enumerate(frames):
                state = track.update(y,start,cmd,np.asarray(p['predicted'][0]),tick)
                if name=='carry':
                    d = p['descent128']
                    a = d['rows'][d['selected']]
                    measured = track.guard(z['observed'][0],True,a['memory_risk'],a['memory_support'])
                    event = meta['events'][k][frame]
                    for key,v in measured.items():
                        if isinstance(v,float):
                            np.testing.assert_allclose(v,event[key],atol=1.e-5,rtol=0.)
                        elif v!=event[key]:
                            raise ValueError('Different bridge state')
                for i in np.flatnonzero(track.stale):
                    truth = z['state'][t,i,:7]
                    last = track.last[i]
                    label = np.r_[1000.*(truth[:3]-last[:3]),r.increment(last[3:],truth[3:])]
                    rows.append((int(i>0),track.features[i],label))
    return rows


def train_head(rows):
    coeff = np.zeros((2,3,2))
    for body in (0,1):
        sub = [row for row in rows if row[0]==body]
        for j,axes in enumerate(([0,1],[2],[3,4,5])):
            x = np.vstack([v[axes] for _,v,_ in sub])
            y = np.concatenate([v[axes] for _,_,v in sub])
            w = np.ones(len(y))
            for _ in range(8):
                gram = x.T@(w[:,None]*x)+np.eye(2)*(.04 if j==2 else 2.)
                beta = np.linalg.solve(gram,x.T@(w*y))
                w = np.minimum(1.,(.08 if j==2 else 3.)/np.maximum(abs(x@beta-y),1.e-9))
            coeff[body,j] = np.clip(beta,-.15,1.5)
    return coeff


def metrics(rows,net):
    if not rows:
        return dict(count=0)
    b,x,y = map(np.stack,zip(*rows,strict=True))
    delta = (x*net[b][:,[0,0,1,2,2,2]]).sum(-1)
    def summarize(err):
        return dict(mean=float(err.mean()),p95=float(np.percentile(err,95)))
    def score(d):
        xyz = r.bounded(d[:,:3],55.)
        angle = r.increment(r.Rotation.from_rotvec(y[:,3:]).as_quat(),
                            r.Rotation.from_rotvec(r.bounded(d[:,3:],1.2)).as_quat())
        return dict(xy_mm=summarize(np.linalg.norm(y[:,:2]-xyz[:,:2],axis=1)),
                    height_mm=summarize(abs(y[:,2]-xyz[:,2])),
                    angle_deg=summarize(np.degrees(np.linalg.norm(angle,axis=1))))
    return dict(count=len(rows),hold=score(delta*0.),bridge=score(delta))


def calibrate(coeff,rows):
    mix = np.arange(0.,1.01,.125)
    out = coeff.copy()
    for i in (0,1):
        sub = [row for row in rows if row[0]==i]
        grid = [metrics(sub,coeff*v)['bridge'] for v in mix]
        for j,name in enumerate(('xy_mm','height_mm','angle_deg')):
            opt = np.argmin([g[name]['mean']+.25*g[name]['p95'] for g in grid])
            out[i,j] *= mix[opt]
    return out


def run(publish=False,audit=False,root=None):
    files = {}
    if audit:
        root = r.ROOT.parent if root is None else root
        path = root/'scores/rebuild.json'
        net = r.load()
        rows = examples('carry',files,net,root)
        report = dict(sources=files,all=metrics(rows,net),target=metrics([e for e in rows if not e[0]],net),
                      neighbor=metrics([e for e in rows if e[0]],net))
        print('Online reconstruction',report['all'])
    else:
        path = r.ROOT/'fit.json'
        train = examples('belief',files)+examples('steady',files)
        tune = examples('choice',files)
        net = calibrate(train_head(train),tune)
        test = examples('evidence',files)
        report = dict(sources=files,training=metrics(train,net),calibration=metrics(tune,net),
                      historical=metrics(test,net),coeff=net.tolist())
        print('V167 historical',report['historical'])
        if publish:
            if path.exists() or r.WEIGHTS.exists():
                raise FileExistsError(path)
            path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(r.WEIGHTS,coeff=net)
        np.testing.assert_allclose(r.load(),net,rtol=0.,atol=1.e-10)
    report['weights'] = digest(r.WEIGHTS)
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,report)
    else:
        compare(report,read(path),'visual bridge')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('root',type=Path,nargs='?')
    cli.add_argument('--audit',action='store_true')
    run(**vars(cli.parse_args()))
