"""Image-only push and release supervision, independent of PhysX state."""
import numpy as np

from passage_lab import servo as previous
from refine_lab.servo import HZ, FIRST


class Guard:
    include_lift = True

    def __init__(self,fast,neighbor):
        self.period = 8 if fast else 16
        self.hz = HZ/self.period
        self.neighbor = neighbor
        self.last = self.peak = None

    def schedule(self,cmd):
        return range(FIRST,round(HZ*(cmd[4]+.16)),self.period)

    def feedback(self,pose,start,reset,goal,cmd,predicted,tick,previous_delta):
        """Project ongoing outward travel, including the first part of the lift."""
        along = cmd[2:4]-cmd[:2]
        along = along/max(1.e-9,np.linalg.norm(along))
        lift = tick>=int(HZ*cmd[4])
        if lift or self.neighbor:
            q = previous_delta.copy()
        else:
            q = previous.Feedback.feedback(pose,start,reset,goal,cmd,predicted,tick,previous_delta)
        drift = np.linalg.norm(pose[1:,:2]-reset[1:,:2],axis=1)
        seen = np.isfinite(pose[1:]).all(axis=1)
        if self.last is None:
            self.last = np.linalg.norm(start[1:,:2]-reset[1:,:2],axis=1)
            self.peak = self.last.copy()
        # Project one 33 ms interval. The cap limits response to registration jumps.
        growth = np.clip((drift-self.last)*8/self.period,0.,.004)
        projected = np.where(seen,drift+.85*growth,self.peak)
        self.last = np.where(seen,drift,self.last)
        self.peak = np.maximum(self.peak,self.last)
        if projected.max()>.016 or self.peak.max()>.017:
            pressure = max(projected.max(),self.peak.max())-.016
            retreat = np.clip(1.35*pressure,0.,.008)
            braking = min(-retreat,float(previous_delta@along))
            q -= along*max(0.,float(q@along)-braking)
        # Changing the lateral direction during lift risks re-contact.
        if lift:
            q = previous_delta+along*min(0.,float((q-previous_delta)@along))
        return q*min(1.,.010/max(np.linalg.norm(q),1.e-9))


def select(mode,index,plan):
    if mode in ('v112','v46','nolift') or not index or not plan['commands']:
        return previous.select('full',index,plan)
    h = plan['horizon']
    winner = h['finalists'][h['selected']]
    warning = h.get('warning',{})
    # The score belongs to the selected action, even after a shortcut.
    peak = max(row[0] for row in winner['raw_peaks_mm'])
    neighbor = bool(winner['body'])
    fast = (warning.get('radius_deg',0.)>=24. or warning.get('tail_prob',0.)>=.15
            or peak>=14. or neighbor or h['reserve']['active'] or 'rescue' in h)
    return Guard(fast,neighbor)


def frequency(policy):
    if policy is None:
        return 0.
    return getattr(policy,'hz',7.5 if policy is previous.Sparse else 15.)
