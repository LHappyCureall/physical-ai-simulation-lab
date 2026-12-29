"""Estimate free-space paddle tracking using completed V120 and V124 motions only."""
from argparse import ArgumentParser
from hashlib import sha256

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import robot,sweep


def records():
    """Mask trajectories with hand impulses before the horizontal push."""
    keys,starts,tracks,hold = [],[],[],[]
    for module,arms in ((robot.v120,('v116','full')),(robot.v124,('v120','full'))):
        root = module.ROOT/'paired'
        for s in robot.FAMILIES:
            for k in range(27):
                for mode in arms:
                    f = root/s/f'{mode}-{k:03d}.npz'
                    keys.append(digest(f))
                    with np.load(f,allow_pickle=False) as z:
                        commands,ticks,tcp,paddle = (z[n] for n in ('actions','ticks','tcp','paddle'))
                        for i,c in enumerate(commands):
                            t = ticks[i]+156
                            if paddle[t-156:t+96].max()>0.:
                                continue
                            starts.append(c[:2])
                            tracks.append(tcp[t+sweep.KNOTS]-np.r_[c[:2],0.])
                            hold.append(k>=22)
    return (np.asarray(starts),np.asarray(tracks),np.asarray(hold),
            sha256(''.join(keys).encode('ascii')).hexdigest())


def measure(x,y,w,hold):
    errors = (x[hold]@w-y[hold].reshape(-1,w.shape[1])).reshape(-1,len(sweep.KNOTS),3)
    mag = 1000.*np.linalg.norm(errors[:,:,:2],axis=2)
    return dict(strokes=len(errors),p95_mm=np.percentile(mag,95,axis=0).tolist(),
                lateral_mm=float(np.mean(mag)),vertical_mm=float(1000.*np.mean(abs(errors[:,:,2]))))


def train(publish=False):
    starts,y,hold,sources = records()
    x = sweep.features(starts)
    w = np.linalg.solve(x[~hold].T@x[~hold]+.0001*np.eye(x.shape[1]),
                        x[~hold].T@y[~hold].reshape((~hold).sum(),-1))
    p = robot.SWEEP
    if publish:
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('xb') as f:
            np.savez_compressed(f,ticks=sweep.KNOTS,weights=w)
    np.testing.assert_allclose(sweep.load(),w,atol=1.e-8)
    r = dict(sha256=digest(p),sources=sources,fit=measure(x,y,w,~hold),
             hold=measure(x,y,w,hold),knots=sweep.KNOTS.tolist())
    path = p.with_name('fit.json')
    if publish:
        save(path,r)
    else:
        compare(r,read(path),'Paddle tracking')
    print(r)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
