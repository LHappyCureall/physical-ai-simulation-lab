"""V154. Bias and uncertainty correction for noisy, intermittently visible RGB-D poses."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from belief_lab import vision as previous
from belief_lab.vision import preflight

ROOT = Path(__file__).resolve().parents[1]/'reference/steady/vision'
WEIGHTS = ROOT/'weights.npz'
N = 48
GROUPS = 16


@lru_cache(maxsize=2)
def load(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as f:
        net = {k:f[k] for k in f.files}
    shapes = dict(coef=(N,2),floor=(GROUPS,2))
    if (net.keys()!=shapes.keys() or any(v.shape!=shapes[k] or not np.isfinite(v).all()
            for k,v in net.items()) or (net['floor']<=0.).any()):
        raise ValueError('Invalid randomized RGB-D model')
    for v in net.values():
        v.flags.writeable = False
    return net


def features(raw,base,start,prior,gap):
    """One row per visible object. The age flag is set on the first view after an outage."""
    # Height and apparent tilt indicate the reliability of the fitted surface.
    # Face normal and rotation features are invariant to quaternion sign.
    f = previous.features(raw,start,False)
    h = np.clip(10000.*(raw[:,2]-start[:,2]),-3.,3.)
    noisy = (np.abs(h)>.12).astype(int)
    side = (f[:,5]>.60).astype(int)
    delta = 1000.*(raw[:,:2]-base[:,:2])
    ds = 1000.*(base[:,:2]-start[:,:2])
    dp = 1000.*(base[:,:2]-prior[:,:2])
    near = (np.linalg.norm(ds,axis=1)<1.2).astype(int)
    calm = (np.linalg.norm(dp,axis=1)<1.2).astype(int)
    jump = np.abs((raw[:,3:]*prior[:,3:]).sum(1))<np.cos(np.deg2rad(15.))
    status = np.column_stack((noisy,side,near,calm,gap,jump))
    group = noisy+2*side+4*near+8*gap.astype(int)
    x = np.column_stack((f,h,abs(h),status,delta,delta*status[:,0:1],delta*status[:,1:2],
                         ds*near[:,None],ds*(near*noisy)[:,None],
                         dp*calm[:,None],dp*(calm*noisy)[:,None],
                         f[:,1:3]*h[:,None],f[:,1:3]*noisy[:,None],
                         f[:,7:9]*noisy[:,None],f[:,7:9]*side[:,None]))
    return np.clip(x,-3.,3.),group


def correction(raw,base,x,coef):
    shift = np.clip(x@coef,-.35,.35)
    # Bound both this increment and the cumulative change from the raw measurement.
    return raw+np.clip(base+shift-raw,-.8,.8)


class Filter:
    """Use the frozen V149 recurrence as a causal state, then correct its output."""
    def __init__(self,net=None):
        self.net = load() if net is None else net
        self.parent = previous.Filter()
        self.report = {}

    def update(self,pose,start,cmd,tick):
        raw = np.asarray(pose,dtype=float)
        origin = np.asarray(start,dtype=float)
        prior = getattr(self.parent,'previous',origin).copy()
        old_tick = self.parent.tick
        gap = getattr(self.parent,'age',np.zeros(3))>0
        estimate = self.parent.update(raw,origin,cmd,tick)
        seen = np.isfinite(raw).all(1)
        self.rows = features(raw[seen],estimate[seen],origin[seen],prior[seen],gap[seen])
        x,group = self.rows
        self.base = estimate.copy()
        if old_tick<0:
            self.var = self.parent.var.copy()
        self.var[seen] = np.maximum(self.parent.var[seen],self.net['floor'][group])
        if old_tick>=0:
            self.var[~seen] += (.15*min(int(tick)-old_tick,32))**2
        shift = 0.
        if seen.any():
            y = 1000.*raw[seen,:2]
            xy = correction(y,1000.*estimate[seen,:2],x,self.net['coef'])
            estimate[seen,:2] = xy*.001
            shift = float(np.linalg.norm(xy-y,axis=1).max())
        self.report = dict(vision_sigma_mm=float(np.sqrt(self.var.sum(1)).max()),
                           vision_shift_mm=shift,vision_missing=int((~seen).sum()))
        return estimate
