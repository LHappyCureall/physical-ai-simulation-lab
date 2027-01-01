"""V167. Bridge RGB-D outages from the last measured twist and planned motion."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]/'reference/carry/vision'
WEIGHTS = ROOT/'weights.npz'


@lru_cache(maxsize=1)
def load(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as z:
        coeff = z['coeff']
    if coeff.shape!=(2,3,2) or not np.isfinite(coeff).all() or np.max(abs(coeff))>1.5:
        raise ValueError('Invalid visual motion prior')
    coeff.flags.writeable = False
    return coeff


def increment(reference,current):
    return (Rotation.from_quat(current)*Rotation.from_quat(reference).inv()).as_rotvec()


def compose(reference,angle):
    return (Rotation.from_rotvec(angle)*Rotation.from_quat(reference)).as_quat()


def bounded(v,limit):
    return v*np.minimum(1.,limit/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-12))


class Tracker:
    """Never write reconstructed samples into the observed stream."""
    def __init__(self,coeff=None):
        self.coeff = load() if coeff is None else coeff
        self.clock = -1

    def update(self,observed,start,cmd,predicted,tick):
        if tick<=self.clock or tick<0 or not np.isfinite(start).all() or not np.isfinite(predicted).all():
            raise ValueError('Invalid pre-contact state or non-causal observation')
        if self.clock<0:
            self.last = np.asarray(start,dtype=float).copy()
            self.time = np.zeros(3)
            self.twist = np.zeros((3,6))
        self.clock = tick
        visible = np.isfinite(observed).all(1)
        age = tick-self.time
        if visible.any():
            before = self.last[visible]
            now = observed[visible]
            rates = np.column_stack((1000.*(now[:,:3]-before[:,:3]),increment(before[:,3:],now[:,3:])))
            rates /= np.maximum(1.,age[visible,None])
            self.twist[visible] = np.column_stack((bounded(rates[:,:3],1.8),bounded(rates[:,3:],.030)))
            self.last[visible] = now
            self.time[visible] = tick
        self.stale = ~visible
        state = self.last.copy()
        self.features = np.zeros((3,6,2))
        if self.stale.any():
            # Decay the measured twist and interpolate the remaining commanded travel.
            duration = 240.*cmd[4]
            def progress(t):
                return .5*(1.-np.cos(np.pi*np.clip((t-.12*duration)/duration,0.,1.)))
            p = progress(self.time)
            fraction = np.clip((progress(tick)-p)/np.maximum(.12,1.-p),0.,1.)
            decay = 16.*(1.-np.exp(-age/16.))
            self.features[:,:,0] = self.twist*decay[:,None]
            self.features[:,:,1] = np.column_stack((1000.*(predicted[:,:3]-state[:,:3]),
                                                    increment(state[:,3:],predicted[:,3:]))) * fraction[:,None]
            self.features[visible] = 0.
            scales = self.coeff[[0,1,1]][:,[0,0,1,2,2,2]]
            change = (self.features*scales).sum(-1)
            state[:,:3] += .001*bounded(change[:,:3],55.)
            state[:,3:] = compose(state[:,3:],bounded(change[:,3:],1.2))
        self.state = state
        self.age = tick-self.time
        return state

    def guard(self,reset,enabled,risk,support):
        if not enabled:
            return dict(rebuilt=0,rebuild_mm=0.,shadow_drift_mm=0.,shadow_brake=False)
        movement = np.linalg.norm(self.state[:,:2]-self.last[:,:2],axis=1)
        missing = self.stale[1:]
        drift = 1000.*np.linalg.norm(self.state[1:,:2]-reset[1:,:2],axis=1)
        peak = float(np.max(np.where(missing,drift,0.)))
        # More margin for contacts resembling the extreme-event memory.
        return dict(rebuilt=int(self.stale.sum()),rebuild_mm=float(1000.*movement.max()),
                    shadow_drift_mm=peak,shadow_brake=bool(peak>=17.-2.*risk*support))
