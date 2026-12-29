"""V121. Earlier axial braking on visible outward motion in high-risk contacts."""
import numpy as np

from finale_lab.servo import Guard,frequency,select as previous


class ApproachGuard(Guard):
    """Use consecutive observations, never hidden positions or physics truth."""
    def __init__(self,neighbor):
        super().__init__(True,neighbor)
        self.prior = None

    def feedback(self,pose,start,reset,goal,cmd,predicted,tick,previous_delta):
        delta = super().feedback(pose,start,reset,goal,cmd,predicted,tick,previous_delta)
        drift = np.linalg.norm(pose[1:,:2]-reset[1:,:2],axis=1)
        last,self.prior = self.prior,drift
        if last is None or tick>=int(240*cmd[4]):
            return delta
        seen = np.isfinite(pose[1:]).all(1) & np.isfinite(last)
        speed = np.clip(drift-last,0.,.004)
        danger = seen & (drift>=.012) & (speed>=.0004)
        if not danger.any():
            return delta
        # Project two more 30 Hz observations, capped to limit registration jumps.
        forecast = (drift+2.*speed)[danger].max()
        if forecast<=.015:
            return delta
        axis = cmd[2:4]-cmd[:2]
        axis = axis/max(1.e-9,np.linalg.norm(axis))
        retreat = min(.006,.9*(forecast-.015))
        delta = delta-axis*max(0.,float(delta@axis)+retreat)
        return delta*min(1.,.010/max(1.e-9,np.linalg.norm(delta)))


def select(mode,index,plan):
    policy = previous('full' if mode=='v120' else mode,index,plan)
    if mode not in ('v120','v46','noearly') and index in (1,2) and plan['commands']:
        h = plan['horizon']
        chosen = h['finalists'][h['selected']]
        if chosen['early124']['alarm']:
            return ApproachGuard(bool(chosen['body']))
    return policy
