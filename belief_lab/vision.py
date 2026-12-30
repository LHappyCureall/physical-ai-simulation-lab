"""V149. Estimate tabletop motion from the registered RGB-D poses available now."""
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'reference/belief/vision'
WEIGHTS = ROOT/'weights.npz'
N = 18


@lru_cache(maxsize=2)
def load(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as f:
        model = {k:f[k] for k in f.files}
    sizes = dict(bias=(N,2),noise=(2,2,2),anchor=(2,),floor=(2,))
    if (model.keys()!=sizes.keys() or any(v.shape!=sizes[k] or not np.isfinite(v).all()
            or (k!='bias' and v.min()<=0.) for k,v in model.items())):
        raise ValueError('Invalid RGB-D calibration')
    for v in model.values():
        v.flags.writeable = False
    return model


def features(y,start,pre):
    """Measurement features without the true pose or any future observations."""
    q = y[:,3:]
    # Small nonvertical normals are common in oblique depth fits. The feature
    # is a proxy, not the camera identity. Use the top-face normal in world axes.
    tilt = 10000*np.hypot(q[:,0],q[:,1])
    nx = 10000*(q[:,0]*q[:,2]+q[:,1]*q[:,3])
    ny = 10000*(q[:,1]*q[:,2]-q[:,0]*q[:,3])
    dx,dy = (1000*(y[:,:2]-start[:,:2])).T
    z = 1.e6*(y[:,2]-start[:,2])
    near = (dx**2+dy**2<1.2**2).astype(float)
    left = (y[:,0]-.55)*10
    cross = y[:,1]*10
    oblique = np.minimum(1.,tilt)
    return np.clip(np.column_stack((np.ones(len(y)),left,cross,z,abs(z),oblique,
                    np.minimum(tilt,3.),nx,ny,oblique*left,oblique*cross,
                    near,near*dx,near*dy,near*dx**2,near*dy**2,
                    np.full(len(y),float(pre)),near*oblique)),-3.,3.)


def measured(y,start,pre,net):
    f = features(y,start,pre)
    bias = np.clip(f@net['bias'],-.65,.65)
    noisy = (f[:,5]>.60).astype(int)
    return 1000*y[:,:2]-bias,net['noise'][int(pre),noisy]


def inputs(pose,start):
    pose = np.asarray(pose,dtype=float)
    start = np.asarray(start,dtype=float)
    if pose.shape!=(3,7) or start.shape!=pose.shape or not np.isfinite(start).all():
        raise ValueError('Expected a finite start and three pose rows')
    return pose.copy(),start,np.isfinite(pose).all(axis=1)


def preflight(pose,observed):
    """The arm is still above the table. Never hide a stale or missing observation."""
    y,x,visible = inputs(pose,observed)
    small = visible & (np.linalg.norm(y[:,:2]-x[:,:2],axis=1)<.0012)
    if small.any():
        net = load()
        z,r = measured(y[small],x[small],True,net)
        gain = net['anchor']/(net['anchor']+r)
        y[small,:2] = x[small,:2]+gain*(z*.001-x[small,:2])
    return y


class Filter:
    """Single-stroke position, velocity and diagonal uncertainty in mm and physics ticks."""
    def __init__(self,net=None):
        self.net = load() if net is None else net
        self.tick = -1
        self.report = {}

    def update(self,pose,start,cmd,tick):
        y,origin,seen = inputs(pose,start)
        if not np.isfinite(tick) or tick<0 or tick<=self.tick or int(tick)!=tick:
            raise ValueError('Use strictly increasing local exposure ticks')
        if len(cmd)!=5 or not np.isfinite(cmd).all() or cmd[4]<=0.:
            raise ValueError('Invalid push')
        if self.tick<0:
            self.xy = 1000*origin[:,:2]
            self.v = np.zeros_like(self.xy)
            self.var = np.broadcast_to(self.net['anchor'],self.xy.shape).copy()
            self.age = np.zeros(3,dtype=int)
            self.previous = origin.copy()
            self.tick = 0
        dt = int(tick)-self.tick
        self.tick = int(tick)
        self.age += dt
        shift = 0.
        if seen.any():
            raw = y[seen].copy()
            z,r = measured(raw,origin[seen],False,self.net)
            prior = self.xy[seen]
            age = self.age[seen,None]
            # A static prior has low process variance. Release it promptly on
            # impact, on a sustained motion or after a camera outage.
            decay = .4 if tick<240*cmd[4] else .15
            prediction = prior+decay*self.v[seen]*np.minimum(age,16)
            jump = np.linalg.norm(z-prediction,axis=1,keepdims=True)
            mobility = np.maximum(0.,jump-.35)
            diffusion = (.028*np.sqrt(np.minimum(age,32)/8.))**2
            variance = self.var[seen]+diffusion+mobility**2
            gain = variance/(variance+r)
            xy = prediction+gain*(z-prediction)
            # Cap smoothing during fast contact and keep uncertain measurements
            # from creating an arbitrarily large correction.
            xy = z+np.clip(xy-z,-.45,.45)
            xy = 1000*raw[:,:2]+np.clip(xy-1000*raw[:,:2],-.80,.80)
            self.v[seen] = np.clip((xy-prior)/np.maximum(age,1),-1.4,1.4)
            self.var[seen] = np.maximum((1.-gain)*variance,self.net['floor'])
            self.xy[seen] = xy
            self.age[seen] = 0
            y[seen,:2] = xy*.001
            # Blend only small, slow attitude changes on the same quaternion
            # hemisphere. Leave large apparent turns visible to the guard.
            old = self.previous[seen,3:]
            q = raw[:,3:]
            dot = np.sum(old*q,axis=1,keepdims=True)
            slow = (np.abs(dot)>np.cos(np.deg2rad(.45))) & (jump<.65)
            weight = np.where(slow,.6,0.)
            q = (1-weight)*q+weight*np.where(dot<0.,-old,old)
            norm = np.linalg.norm(q,axis=1,keepdims=True)
            y[seen,3:] = q/np.maximum(norm,1.e-12)
            self.previous[seen] = y[seen]
            shift = float(np.linalg.norm(xy-1000*raw[:,:2],axis=1).max())
        # Keep the last observation and expand the uncertainty. The controller
        # still sees a missing measurement, never a synthetic visibility bit.
        self.var[~seen] += (.15*min(dt,32))**2
        self.report = dict(vision_sigma_mm=float(np.sqrt(self.var.sum(1)).max()),
                           vision_shift_mm=shift,vision_missing=int((~seen).sum()))
        return y
