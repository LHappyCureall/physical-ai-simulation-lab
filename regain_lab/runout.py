"""V173. Predict the settled error vector during and after a visual brake."""
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'reference/regain/runout'
WEIGHTS = ROOT/'weights.npz'
HZ = 240
DECEL = .35*9810./HZ**2  # nominal sliding deceleration in mm per tick squared
WIDTH = 9


@lru_cache(maxsize=1)
def load(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as z:
        model = dict(z)
    if set(model)!={'beta','scale'} or model['beta'].shape!=(WIDTH,) or model['scale'].shape!=(3,):
        raise ValueError('Invalid runout head')
    if not all(np.isfinite(v).all() for v in model.values()) or min(model['scale'])<=0.:
        raise ValueError('Invalid runout parameters')
    for v in model.values():
        v.flags.writeable = False
    return model


def bound(v,r):
    return v*min(1.,r/max(1.e-12,np.linalg.norm(v)))


def basis(cmd):
    d = cmd[2:4]-cmd[:2]
    length = np.linalg.norm(d)
    if not np.isfinite(cmd).all() or length<1.e-8 or cmd[4]<=0.:
        raise ValueError('Invalid push')
    u = d/length
    return np.stack((u,[-u[1],u[0]]))


def coast(frame,x,velocity,spacing,cmd,guide,tick,elapsed,age,previous,delta):
    """Vector regression with a passive sliding prior and reflection symmetry."""
    v = bound(frame@velocity,2.5)
    speed = np.linalg.norm(v)
    end = HZ*cmd[4]
    # The interval speed precedes the exposure. Discount its age only
    # during braking. Static observations must never add a displacement.
    lag = .5*min(spacing,elapsed)+age
    prior = v*max(0.,speed/(2.*DECEL)-lag)
    forward = v*np.array([1.,0.])
    guide = bound(frame@(1000.*(guide-x)),40.)
    trim = frame@(1000.*(delta-previous))
    # Keep the correction in the span of observable planar motion.
    moving = min(1.,speed/.5)
    features = np.column_stack((v,v*speed,v*min(lag/8.,2.),v*np.clip((end-tick)/24.,-1.,2.),
                                forward,forward*speed,guide*(moving/20.),trim*(moving/5.),
                                v*min(1.,elapsed/16.)))
    return prior,np.clip(features,-4.,4.),float(speed)


def predict(net,sample):
    prior,features,_ = sample
    return bound(prior+features@net['beta'],52.)


def issue(xy,frame,sigma,supported,age,elapsed):
    """Return a target-motion hint only. The next plan must reobserve and screen it."""
    distance = float(np.linalg.norm(xy))
    if not np.isfinite([*xy,sigma]).all() or sigma<=0.:
        raise ValueError('Invalid runout forecast')
    confidence = 1./(1.+sigma/6.) if supported else 0.
    recommend = bool(confidence>=.45 and distance-sigma>10.)
    amount = min(32.,distance-5.-.5*sigma) if recommend else 0.
    forward,left = frame@xy
    return dict(gap_mm=distance,forward_mm=float(forward),left_mm=float(left),
                xy_mm=xy.tolist(),direction=(xy/max(1.e-12,distance)).tolist(),
                amount_mm=float(amount),request=recommend,confidence=float(confidence),
                uncertainty_mm=float(sigma),supported=bool(supported),age=int(age),elapsed=int(elapsed))


class Estimator:
    """Create once per stroke. Only real sightings update the measured velocity."""

    def __init__(self,model=None):
        self.model = load() if model is None else model
        self.tick = -1
        self.onset = None
        self.seen = 0
        self.height_alarm = False

    def update(self,estimate,reconstructed,start,reset,goal,cmd,predicted,tick,previous,delta,
               row,shadow,sensor):
        if (not np.isfinite(tick) or int(tick)!=tick or tick<=self.tick or tick<0 or
                not np.isfinite(start[0]).all()):
            raise ValueError('Invalid runout clock or reference')
        if self.onset is not None and not row['stop_latched']:
            raise ValueError('Brake released within stroke')
        if self.tick<0:
            self.last = start[0,:2].copy()
            self.time = self.spacing = 0
            self.velocity = np.zeros(2)
        self.tick = tick
        visible = np.isfinite(estimate[0]).all()
        if visible:
            x = estimate[0,:2]
            self.spacing = tick-self.time
            self.velocity = (1000.*(x-self.last)/self.spacing
                             if 0<self.spacing<=32 else np.zeros(2))
            self.last,self.time = x.copy(),tick
            self.seen += 1
            self.height_alarm |= bool(abs(estimate[0,2]-start[0,2])>.004)
        row['runout173'] = None
        if not row['stop_latched']:
            return None
        if self.onset is None:
            self.onset = tick
        elapsed,age = tick-self.onset,tick-self.time
        frame = basis(cmd)
        x = self.last if visible else reconstructed[0,:2]
        noise = sensor['vision_sigma_mm']
        if noise<0. or not np.isfinite([*x,*goal,*predicted[0,:2],*previous,*delta,noise]).all():
            raise ValueError('Invalid runout input')
        sample = coast(frame,x,self.velocity,self.spacing,cmd,predicted[0,:2],tick,elapsed,
                       age,previous,delta)
        # Save the causal sample for offline fitting. No label enters update().
        self.sample = sample
        self.gap = frame@(1000.*(goal-x))
        self.band = 0 if elapsed==0 else 1 if sample[2]>.1 or age else 2
        residual = self.gap-predict(self.model,sample)
        scale = self.model['scale'][self.band]
        sigma = scale+.14*age+.12*min(3.,noise)
        supported = not self.height_alarm and self.seen>=2 and age<=16
        row['runout173'] = issue(residual@frame,frame,sigma,supported,age,elapsed)
        return row['runout173']
