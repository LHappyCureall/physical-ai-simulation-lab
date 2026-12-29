"""V134. Estimate lateral response from real finite differences and adjust the final strokes."""
from argparse import ArgumentParser
from functools import lru_cache

import numpy as np

from focus_lab.servo import clip
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from . import branches

DEST = branches.ROOT.parent/'lateral'
MODEL = DEST/'weights.npz'


def basis(cmd):
    u = np.subtract(cmd[2:4],cmd[:2])
    u = u/max(np.linalg.norm(u),1.e-9)
    return u,np.array([-u[1],u[0]])


def features(start,goal,cmd):
    """Bounded camera and action features, independent of the simulator and material labels."""
    u,v = basis(cmd)
    xy = start[0,:2]
    neighbors = start[1:,:2]-xy
    length = np.linalg.norm(np.subtract(cmd[2:4],cmd[:2]))
    return np.clip(np.array([1.,length/.085-1.,(goal-xy)@u/.06-1.,
                             abs((xy-cmd[:2])@v)/.02,
                             np.linalg.norm(neighbors,axis=1).min()/.08-1.]),-2.,2.)


def response(left,right,cmd):
    """Centered slope, mm of lateral object response per mm of commanded endpoint change."""
    return float(basis(cmd)[1]@np.subtract(left,right)/.008)


def fit(report):
    rows = []
    for r in report['rows']:
        if not r['eligible']:
            continue
        z,_,_ = branches.source(r['split'],r['source'])
        cmd = z['actions'][2]
        x = features(z['observed'][2],z['goal'],cmd)
        dy = response(r['left']['third_xy'],r['right']['third_xy'],cmd)
        rows.append(dict(split=r['split'],case=r['case'],source=r['source'],holdout=r['case']==5,
                         sensitivity=dy,features=x.tolist()))
    train = [r for r in rows if not r['holdout']]
    if len(train)<12:
        raise ValueError('Insufficient physical response pairs')
    x = np.asarray([r['features'] for r in train])
    y = np.asarray([r['sensitivity'] for r in train])
    # Iteratively downweight abrupt contact changes, without dropping signed responses.
    w = np.ones(len(y))
    for _ in range(8):
        gram = x.T@(w[:,None]*x)+np.diag([.01,3.,3.,3.,3.])
        coef = np.linalg.solve(gram,x.T@(w*y))
        w = np.minimum(1.,.35/np.maximum(abs(y-x@coef),1.e-9))
    for r in rows:
        r['prediction'] = float(coef@r['features'])
    def stats(test):
        group = [r for r in rows if r['holdout']==test]
        if not group:
            return dict(n=0)
        a,b = np.array([[r['sensitivity'],r['prediction']] for r in group]).T
        return dict(n=len(group),mae=float(abs(a-b).mean()),median=float(np.median(a)),
                    negative=int((a<0.).sum()),constant_mae=float(abs(a-np.median(y)).mean()))
    return coef,dict(training=stats(False),holdout=stats(True),rows=rows)


def train(publish=False):
    src = branches.ROOT/'audit.json'
    weights,report = fit(read(src))
    path = DEST/'fit.json'
    if publish:
        if path.exists() or MODEL.exists():
            raise FileExistsError(DEST)
        DEST.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(MODEL,weights=weights)
    np.testing.assert_allclose(load(),weights,atol=1.e-10,rtol=0.)
    report.update(source=digest(src),weights=digest(MODEL))
    if publish:
        save(path,report)
    else:
        compare(report,read(path),'Lateral identification')
    print('Fit and withheld slope errors',report['training'],report['holdout'],weights)


@lru_cache(maxsize=1)
def load():
    with np.load(MODEL,allow_pickle=False) as f:
        w = f['weights']
    if w.shape!=(5,) or not np.isfinite(w).all():
        raise ValueError('Invalid response model')
    w.flags.writeable = False
    return w


class Adaptive:
    """Use V132 for braking, estimate cross-track motion from the two most recent visible poses."""
    include_lift = True

    def __init__(self,base,net):
        self.base,self.net = base,net
        self.hz = base.hz
        self.prev = None
        self.peak = 0.

    def schedule(self,cmd):
        return self.base.schedule(cmd)

    def feedback(self,pose,start,reset,goal,cmd,predicted,tick,previous):
        request = self.base.feedback(pose,start,reset,goal,cmd,predicted,tick,previous)
        if tick>=int(240.*cmd[4]) or not np.isfinite(pose).all():
            self.prev = None
            return request
        xy = pose[0,:2]
        self.peak = max(self.peak,float(np.linalg.norm(pose[1:,:2]-reset[1:,:2],axis=1).max()))
        prior,self.prev = self.prev,(tick,xy.copy())
        if prior is None or self.peak>=.014:
            return request
        dt = tick-prior[0]
        u,v = basis(cmd)
        progress = (xy-start[0,:2])@u
        delta = xy-prior[1]
        if (not 0<dt<=32 or np.linalg.norm(delta)>.002*dt or progress<.003
                or np.linalg.norm(goal-xy)>.055 or u@request<-.002):
            return request
        slope = float(features(start,goal,cmd)@self.net)
        if slope<.12:
            return request
        # Project the moving target for at most 50 ms. The inherited along-axis request
        # remains unchanged. Allow at most 1.25 mm additional steering per feedback sample.
        horizon = min(12.,240.*cmd[4]-tick)
        future = xy+clip(delta*horizon/dt,.008)
        cross = v@(goal-future)
        if abs(cross)<.003:
            return request
        gain = np.clip(.18/max(slope,.3),.14,.46)
        side = np.clip(gain*cross,-.004,.004)
        room = np.sqrt(max(0.,.010**2-(u@request)**2))
        old = v@request
        updated = np.clip(old+np.clip(side-old,-.00125,.00125),-room,room)
        return request+v*(updated-old)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
