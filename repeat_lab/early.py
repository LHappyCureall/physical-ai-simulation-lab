"""V147. Brake early using learned neighbor runout and a visual latency margin."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from brake_lab import stop
from . import lateral


ROOT = Path(__file__).resolve().parents[1]/'reference/repeat/early'
WEIGHTS = ROOT/'weights.npz'
N = 11


@lru_cache(maxsize=1)
def load(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as f:
        w = f['coef']
    if w.shape!=(N,) or not np.isfinite(w).all():
        raise ValueError('Invalid braking model')
    w.flags.writeable = False
    return w


def features(x,cmd,tick,mu):
    """One row per neighbor. Positive radial speed, motion budget and visual age."""
    v = x[:,2]/4.
    left = max(0.,240.*cmd[4]-tick)
    length = 1000.*np.linalg.norm(cmd[2:4]-cmd[:2])
    travel = .5*length*(1.+np.cos(np.pi*min(1.,tick/(240.*cmd[4]))))
    z = np.column_stack((np.ones(len(x)),x[:,1]/15.,v,v*v,v*left/20.,
                         x[:,4]/8.,v*travel/16.,v*length/100.,v*(mu-.35)*10.,
                         v*x[:,1]/15.,np.full(len(x),travel/16.)))
    if not np.isfinite(z).all():
        raise ValueError('Invalid braking features')
    return np.clip(z,-4.,4.)


def estimate(x,z,coef):
    """Runout after a negative request, plus one 8-tick reaction margin and stale travel."""
    return np.clip(z@coef,0.,25.),x[:,2]+x[:,4]


def warning(x,z,coef,cmd,tick):
    runout,reserve = estimate(x,z,coef)
    peaks = x[:,1]+runout+reserve
    # Demand outward motion from the same neighbor, not a different faster body.
    risky = (x[:,2]>=.8)&(peaks>=19.25)
    idx = int(np.argmax(np.where(risky,peaks,-1.))) if risky.any() else int(np.argmax(peaks))
    alarm = bool(tick<int(240.*cmd[4])-5 and risky[idx])
    return alarm,float(runout[idx]),float(peaks[idx])


class Controller:
    """Add a bounded negative request to the V146 wrapper, held through lift."""
    include_lift = True

    def __init__(self,base,p,*,lateral_enabled=True,early_enabled=True):
        self.base = lateral.Controller(base,p,enabled=lateral_enabled)
        self.hz,self.enabled = base.hz,early_enabled
        self.events = []
        self.observer = stop.Observer()
        self.hold = 0.
        self.weights = load()

    def schedule(self,cmd):
        return self.base.schedule(cmd)

    def feedback(self,pose,start,reset,goal,cmd,predicted,tick,previous):
        request = self.base.feedback(pose,start,reset,goal,cmd,predicted,tick,previous)
        event = self.base.events[-1].copy()
        x,_ = self.observer.update(pose,start,reset,cmd,tick)
        z = features(x,cmd,tick,self.base.mu)
        alarm,runout,peak = warning(x,z,self.weights,cmd,tick)
        if self.enabled and alarm and not event['latched']:
            self.hold = max(self.hold,min(5.,2.+.6*(peak-19.25)))
        extra = 0.
        if self.hold:
            u,v = lateral.prior.basis(cmd)
            room = np.sqrt(max(0.,.010**2-float(v@request)**2))
            extra = max(0.,float(u@request)+min(.001*self.hold,room))
            request = request-extra*u
        event.update(early_alarm=alarm,early_latched=bool(self.hold),early_trim_mm=float(1000.*extra),
                     runout_mm=runout,early_peak_mm=peak,base_alarm=event['alarm'],
                     base_latched=event['latched'],base_trim_mm=event['trim_mm'],
                     alarm=alarm or event['alarm'],latched=bool(self.hold) or event['latched'],
                     trim_mm=event['trim_mm']+float(1000.*extra))
        self.events.append(event)
        return request
