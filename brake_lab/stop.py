"""V141. Forecast neighbor travel at the servo rate and replan the remaining advance."""
from functools import lru_cache
from pathlib import Path
import numpy as np

from reserve_lab.servo import frequency

ROOT = Path(__file__).resolve().parents[1]/'reference/brake/stop'
WEIGHTS = ROOT/'weights.npz'
LIMIT = 20.


class Observer:
    """One independent radial velocity per visible neighbor. Never difference two bodies."""

    def __init__(self):
        self.last = [None,None]
        self.tick = -1

    def update(self,pose,start,origin,cmd,tick):
        if tick<=self.tick or not np.isfinite(origin).all() or not np.isfinite(start).all():
            raise ValueError('Noncausal exposure or invalid reference')
        self.tick = tick
        end = int(240.*cmd[4])
        points = pose[1:,:2]
        valid = np.isfinite(pose[1:]).all(1)
        vectors = 1000.*(points-origin[1:,:2])
        rows = []
        for i in range(2):
            prev = self.last[i]
            if prev is None:
                prev = (0,1000.*(start[i+1,:2]-origin[i+1,:2]),0.)
            t0,x0,v = prev
            gap = tick-t0
            x = x0
            if valid[i]:
                x = vectors[i]
                if 0<gap<=32:
                    v = float((np.linalg.norm(x)-np.linalg.norm(x0))/gap)
                    v = max(0.,min(v,1.4))
                else:
                    v = 0.
                self.last[i] = tick,x.copy(),v
            age = 0 if valid[i] else min(gap,16)
            if not valid[i] and gap>24:
                v = 0.
            d = float(np.linalg.norm(x))
            ahead = min(max(end+10-tick,0),20)
            advance = v*(ahead+age)
            progress = tick/end
            rows.append([1.,d,v*8.,advance,age*v,d*progress,min(d,8.),max(0.,d-12.),
                         float(valid[i]),max(0.,1.-progress)*v*16.])
        return np.array(rows),int(valid.sum())


def predict(net,x):
    gain = np.clip(x@net,0.,25.)
    # Retain a short velocity extrapolation when the historical fit shrinks a fast event.
    return np.maximum(gain,.8*x[...,3])+x[...,1]


@lru_cache(maxsize=1)
def load(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as data:
        w = data['coef']
    if w.shape!=(10,) or not np.isfinite(w).all():
        raise ValueError('Invalid braking coefficients')
    w.flags.writeable = False
    return w


def choose(peak,previous):
    """One-dimensional MPC. A mm of retreat removes at most 0.65 mm of predicted drift."""
    trims = (0.,3.,6.,8.,10.)
    def cost(u):
        violation = max(0.,peak-.65*u-17.)
        return violation**2+.055*u*u+.018*(u-previous)**2
    return min(trims,key=cost)


class Controller:
    include_lift = True

    def __init__(self,base,weights,enabled=True):
        self.base,self.weights,self.enabled = base,weights,enabled
        self.hz = frequency(base)
        self.observer = Observer()
        self.trim = 0.
        self.events = []

    def schedule(self,cmd):
        return self.base.schedule(cmd)

    def feedback(self,pose,start,reset,goal,cmd,predicted,tick,previous):
        base = self.base.feedback(pose,start,reset,goal,cmd,predicted,tick,previous)
        x,n = self.observer.update(pose,start,reset,cmd,tick)
        d = float(x[:,1].max())
        peak = float(predict(self.weights,x).max())
        end = int(240.*cmd[4])
        alarm = bool(.40*end<=tick<end and peak>=LIMIT-.75 and
                     (x[:,2].max()>=.8 or d>=19.))
        if alarm and self.enabled:
            self.trim = max(self.trim,choose(peak,self.trim))
        delta = 0.
        if self.trim:
            u = cmd[2:4]-cmd[:2]
            u = u/max(np.linalg.norm(u),1.e-9)
            along = float(base@u)
            side = base-u*along
            # Never add forward travel or relax an inherited stop. Keep lateral steering.
            cap = np.sqrt(max(0.,.010**2-float(side@side)))
            delta = max(0.,along+min(cap,self.trim*.001))
            base = base-delta*u
        self.events.append(dict(tick=int(tick),drift_mm=d,forecast_mm=peak,visible=n,
                                alarm=alarm,latched=bool(self.trim),trim_mm=float(1000.*delta)))
        return base
