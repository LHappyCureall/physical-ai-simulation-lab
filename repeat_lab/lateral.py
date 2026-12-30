"""V146. Predict the signed cross-track miss from a causal visual prefix."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from pivot_lab import lateral_control as prior


ROOT = Path(__file__).resolve().parents[1]/'reference/repeat/lateral'
WEIGHTS = ROOT/'weights.npz'
N = 16


@lru_cache(maxsize=1)
def load(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as f:
        w = f['coef']
    if w.shape!=(N,) or not np.isfinite(w).all():
        raise ValueError('Invalid lateral forecast')
    w.flags.writeable = False
    return w


def features(pose,start,goal,cmd,predicted,tick,previous,mu,prev):
    """Return signed features, current goal error and gate inputs, or skip an unreliable sample."""
    left = int(240.*cmd[4])-tick
    if prev is None or left<6 or not np.isfinite(pose[0]).all():
        return None
    dt = tick-prev[0]
    x = pose[0,:2]
    dx = 1000.*(x-prev[1])
    if not 0<dt<=32 or np.linalg.norm(dx)>2.5*dt:
        return None
    u,v = prior.basis(cmd)
    moved = 1000.*(x-start[0,:2])
    distance = 1000.*np.linalg.norm(goal-x)
    forward,across = u@moved,v@moved
    gap = 1000.*v@(goal-x)
    side = 1000.*v@(start[0,:2]-cmd[:2])
    nominal = 1000.*v@(predicted[0,:2]-x)
    # Approximate remaining pusher travel on the prescribed clock, before the arm's tracking lag.
    length = 1000.*np.linalg.norm(cmd[2:4]-cmd[:2])
    remain = .5*(1.+np.cos(np.pi*tick/(240.*cmd[4])))*length
    speed = u@dx/dt
    slip = v@dx/dt
    setpoint = 1000.*v@previous
    z = np.array([nominal/10.,slip*4.,slip*left/6.,slip*speed*3.,slip*(mu-.35)*30.,
                  across/10.,across*left/300.,across*speed/10.,side/15.,side*remain/450.,
                  setpoint/3.,setpoint*left/90.,setpoint*speed/4.,gap/20.,
                  nominal*remain/300.,nominal*forward/500.])
    if not np.isfinite(z).all():
        raise ValueError('Invalid prediction inputs')
    return np.clip(z,-4.,4.),float(gap),float(forward),float(distance),float(nominal)


def predict(w,z):
    return float(np.clip(z@w,-20.,20.))


def steer(request,u,v,error,slope):
    """Bounded update regularized against the inherited request. Preserve longitudinal braking."""
    if abs(error)<=6. or slope<.08:
        return request
    old = 1000.*float(v@request)
    # Minimize (excess - slope*change)^2 + 0.45*change^2, suppressing oversteer.
    excess = error-np.copysign(4.,error)
    change = np.clip(excess*slope/(.45+slope*slope),-1.6,1.6)
    cap = min(5.,np.sqrt(max(0.,100.-(1000.*float(u@request))**2)))
    if abs(old)>cap:
        return request
    return request+.001*(np.clip(old+change,-cap,cap)-old)*v


class Controller:
    """Wrap V141. The nominal model is read once per contact. No access to simulator state."""
    include_lift = True

    def __init__(self,base,p,enabled=True):
        self.base,self.hz,self.enabled = base,base.hz,enabled
        self.events = []
        self.target = p['horizon']['body']==0
        self.mu = float(p['estimated_friction'])
        self.prev = self.slope = None
        self.peak = 0.
        self.weights = load()

    def schedule(self,cmd):
        return self.base.schedule(cmd)

    def feedback(self,pose,start,reset,goal,cmd,predicted,tick,previous):
        original = self.base.feedback(pose,start,reset,goal,cmd,predicted,tick,previous)
        row = self.base.events[-1].copy()
        self.peak = max(self.peak,row['drift_mm'])
        request = original
        u,v = prior.basis(cmd)
        observation = features(pose,start,goal,cmd,predicted,tick,previous,self.mu,self.prev)
        if np.isfinite(pose[0]).all():
            self.prev = tick,pose[0,:2].copy()
        if self.slope is None:
            self.slope = float(prior.features(start,goal,cmd)@prior.load())
        error = None
        if self.target and observation is not None:
            z,gap,progress,distance,_ = observation
            error = gap-predict(self.weights,z)
            if (self.enabled and not row['latched'] and self.peak<12. and row['visible']==2
                    and row['forecast_mm']<15. and progress>=2. and 8.<distance<70.
                    and u@original>=-.002):
                request = steer(original,u,v,error,self.slope)
        row.update(cross_error_mm=error,side_gain=self.slope,
                   lateral_mm=float(1000.*v@(request-original)))
        self.events.append(row)
        return request
