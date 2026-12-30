"""V151. Coupled progress and lateral corrections in the push frame."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from repeat_lab import lateral

ROOT = Path(__file__).resolve().parents[1]/'reference/belief/joint'
WEIGHTS = ROOT/'weights.npz'
NF,NS = 25,22
GRID = np.array([(f,s) for f in (0.,1.,2.,3.,4.) for s in (0.,-.75,.75,-1.5,1.5)])


@lru_cache(maxsize=1)
def load(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as z:
        coef = z['coef']
    if coef.shape!=(NF+NS+4,) or not np.isfinite(coef).all():
        raise ValueError('Invalid V151 coefficients')
    coef.flags.writeable = False
    return coef


def measure(pose,start,goal,cmd,guide,tick,previous,mu,mass,prev):
    sample = lateral.features(pose,start,goal,cmd,guide,tick,previous,mu,prev)
    if sample is None:
        return None
    z,_,advance,distance,_ = sample
    if advance<2. or not 8.<distance<70.:
        return None
    axes = np.stack(lateral.prior.basis(cmd))
    xy = pose[0,:2]
    speed,slip = 1000.*(axes@(xy-prev[1]))/(tick-prev[0])
    gap = 1000.*(axes@(goal-xy))
    nominal = 1000.*(axes@(guide[0,:2]-xy))
    along,side = 1000.*(axes@previous)
    length = 1000.*np.linalg.norm(cmd[2:4]-cmd[:2])
    remain = 240.*cmd[4]-tick
    travel = .5*length*(1.+np.cos(np.pi*tick/(240.*cmd[4])))
    offset = 1000.*axes[1]@(start[0,:2]-cmd[:2])
    # Even fore-aft features and odd signed lateral features under reflection.
    x = np.array([1.,nominal[0]/25.,travel/20.,speed,remain/30.,advance/35.,
                  speed*remain/25.,speed*travel/25.,speed**2,abs(slip)*3.,
                  abs(slip)*remain/10.,slip*offset/8.,along/4.,abs(side)/3.,
                  gap[0]/30.,abs(gap[1])/15.,length/70.,abs(offset)/15.,
                  (mu-.35)*10.,(mass-.22)*10.,travel*(mu-.35)/2.,
                  (nominal[0]-travel)*speed/20.,advance*remain/900.,
                  travel*remain/500.,speed*along/4.])
    y = np.r_[z,slip*travel/6.,slip*advance/8.,side*travel/60.,
              offset*speed/15.,nominal[1]*speed/10.,slip*(mass-.22)*20.]
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Nonfinite command or property estimate')
    return np.clip(x,-4.,4.),np.clip(y,-4.,4.),gap,nominal,speed


def forecast(coef,sample):
    x,y = sample[:2]
    return np.clip([x@coef[:NF],y@coef[NF:NF+NS]],[-5.,-20.],[80.,20.])


def optimize(error,request,previous,axes,response,remaining):
    """Solve a small discrete two-axis least-squares problem in millimetres."""
    original = 1000.*(axes@request)
    if min(original[0],1000.*(axes[0]@previous))<-.0001 or np.linalg.norm(error)<=7.:
        return np.zeros(2),0.
    commands = original+GRID
    # A late setpoint sees only a fraction of the historical full-stroke response.
    jac = min(.85,remaining/20.)*response
    after = error-GRID@jac.T
    cost = (after**2).sum(axis=1)+.55*(GRID[:,0]**2)+.85*(GRID[:,1]**2)
    valid = ((commands[:,0]<=5.) & (np.abs(commands[:,1])<=5.)
             & ((commands**2).sum(axis=1)<=100.)
             & ((GRID[:,0]==0.)|(error[0]>4.))
             & ((GRID[:,1]==0.)|(GRID[:,1]*error[1]>0.) & (abs(error[1])>5.)))
    valid[0] = True
    j = int(np.argmin(np.where(valid,cost,np.inf)))
    gain = float(np.linalg.norm(error)-np.linalg.norm(after[j]))
    return (GRID[j],gain) if gain>.05 else (np.zeros(2),0.)


class Controller:
    """Layer on top of the V148 controller, with braking and visibility vetoes."""
    include_lift = True

    def __init__(self,base,p,enabled=True):
        self.base,self.hz,self.enabled = base,base.hz,enabled
        self.target = p['horizon']['body']==0
        self.mu,self.mass = float(p['estimated_friction']),float(p['estimated_mass'])
        self.events = []
        self.prev = None
        self.peak = 0.
        self.braked = False
        self.coef = load()

    def schedule(self,cmd):
        return self.base.schedule(cmd)

    def feedback(self,pose,start,reset,goal,cmd,predicted,tick,previous):
        request = self.base.feedback(pose,start,reset,goal,cmd,predicted,tick,previous)
        row = self.base.events[-1].copy()
        self.peak = max(self.peak,row['drift_mm'])
        sample = measure(pose,start,goal,cmd,predicted,tick,previous,self.mu,self.mass,self.prev)
        if np.isfinite(pose[0]).all():
            self.prev = tick,pose[0,:2].copy()
        axes = np.stack(lateral.prior.basis(cmd))
        self.braked = bool(self.braked or row['alarm'] or row['latched'] or
                           row['trim_mm']>1.e-6 or axes[0]@request < -1.e-7)
        forward = side = None
        change,gain = np.zeros(2),0.
        if self.target and sample is not None:
            error = sample[2]-forecast(self.coef,sample)
            forward,side = map(float,error)
            left = int(240.*cmd[4])-tick
            if (self.enabled and not self.braked and row['visible']==2 and np.isfinite(pose).all()
                    and self.peak<12. and max(row['forecast_mm'],row['early_peak_mm'])<15.
                    and sample[4]>=.05 and left<=34 and np.linalg.norm(sample[2]-sample[3])<=25.):
                change,gain = optimize(error,request,previous,axes,self.coef[-4:].reshape(2,2),left)
                if gain:
                    request = request+.001*(change@axes)
        row.update(predicted_gap_mm=forward,predicted_side_mm=side,
                   joint_forward_mm=float(change[0]),joint_left_mm=float(change[1]),
                   joint_active=bool(gain),joint_gain_mm=gain)
        self.events.append(row)
        return request
