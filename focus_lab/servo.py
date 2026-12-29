"""Predict near-term target progress and lateral drift without reading physics state."""
import numpy as np
from reserve_lab.servo import frequency


def clip(v,limit):
    return v*min(1.,limit/max(np.linalg.norm(v),1.e-12))


class Fine:
    """Retain the V128 brake and smooth setpoint ramp. Update from two visual measurements."""
    include_lift = True

    def __init__(self,base,neighbor):
        self.base, self.neighbor = base,neighbor
        self.hz = frequency(base)
        self.last = self.tick = None
        self.peak = 0.

    def schedule(self,cmd):
        return self.base.schedule(cmd)

    def feedback(self,pose,start,reset,goal,cmd,predicted,tick,previous):
        base = self.base.feedback(pose,start,reset,goal,cmd,predicted,tick,previous)
        u = cmd[2:4]-cmd[:2]
        u = u/max(np.linalg.norm(u),1.e-9)
        v = np.array([-u[1],u[0]])
        visible = np.isfinite(pose).all(1)
        drift = np.linalg.norm(pose[1:,:2]-reset[1:,:2],axis=1)
        if visible[1:].any():
            self.peak = max(self.peak,float(drift[visible[1:]].max()))
        if self.neighbor or not visible[0] or tick>=int(240.*cmd[4]):
            return base
        x = pose[0,:2]
        old,t = self.last,self.tick
        self.last,self.tick = x.copy(),tick
        if old is None or tick<=t or tick-t>32:
            return base
        remain = 240.*cmd[4]-tick
        progress = u@(x-start[0,:2])
        # Require a real advance and suppress jumps from partial silhouettes.
        delta = x-old
        if progress<.003 or np.linalg.norm(delta)>.002*(tick-t):
            return base
        ahead = min(12.,remain+3.)/(tick-t)
        future = x+clip(delta*ahead,.009)
        error = goal-future
        along,cross = u@error,v@error
        if np.linalg.norm(goal-x)>.042:
            return base
        # Do not add thrust near a drift limit, or undo the inherited emergency stop.
        if along<.002 and u@delta>0.:
            base -= u*max(0.,u@base+min(.008,.75*(.002-along)))
        if self.peak<.014 and visible[1:].all() and np.linalg.norm(goal-x)>.008:
            side = np.clip(.22*cross,-.0025,.0025)
            base += v*np.clip(side-v@base,-.0013,.0013)
            if (along>.010 and remain<28. and abs(cross)<.009 and
                    min(u@previous,u@base)>-.0001 and u@delta>=0.):
                base += u*max(0.,min(.003,.40*(along-.009))-u@base)
        return clip(base,.010)
