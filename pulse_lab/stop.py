"""V169. Visual warning and a one-way speed cap on the corrected Franka path."""
import numpy as np


HZ = 240
COAST = 4
HORIZON = 14
MIN_TRAVEL = 2.5


def direction(cmd):
    travel = cmd[2:4]-cmd[:2]
    length = np.linalg.norm(travel)
    if not (np.isfinite(cmd).all() and cmd[4]>0. and length>0.):
        raise ValueError('Invalid stroke')
    return travel/length,float(length)


class Stop:
    """One causal observer per stroke, using RGB-D and the selected nominal command."""

    def __init__(self):
        self.tick = -1
        self.latched = False

    def apply(self,estimate,reconstructed,start,reset,goal,cmd,predicted,tick,previous,
              delta,row,shadow,sensor,enabled):
        u,length = direction(cmd)
        if (tick<=self.tick or not np.isfinite(reconstructed[1:,:2]).all()
                or not np.isfinite(reset[1:,:2]).all() or not np.isfinite(start[1:,:2]).all()):
            raise ValueError('Noncausal or invalid brake observation')

        def radii(x):
            return 1000.*np.linalg.norm(x[1:,:2]-reset[1:,:2],axis=1)

        if self.tick<0:
            self.times = np.zeros(2)
            self.last = radii(start)
            self.speed = np.zeros(2)
        self.tick = int(tick)
        visible = np.isfinite(estimate[1:]).all(1)
        x = np.where(visible,radii(estimate),radii(reconstructed))
        gap = tick-self.times
        # Never infer outward velocity from prediction alone. A hidden pose
        # can support a short coast from the last measured velocity.
        v = np.clip((x-self.last)/np.maximum(gap,1.),0.,1.5)
        self.speed[visible] = np.where(gap<=32,v,0.)[visible]
        self.last[visible] = x[visible]
        self.times[visible] = tick
        rates = np.where(tick-self.times<=16,self.speed,0.)

        end = HZ*cmd[4]
        left = max(0.,end-tick)
        travel = 500.*length*(1.+np.cos(np.pi*min(1.,tick/end)))
        projected = x+rates*min(HORIZON,left+COAST)
        # Independently corroborate with the inherited runout forecast.
        # The radial displacement and rate must belong to the same body.
        danger = ((rates>=.19)&(x>=10.)&(projected>=20.)&
                  (row['forecast_mm']>=19.)&(left>0.))
        alarm = bool(np.any(danger))
        j = int(np.argmax(np.where(danger,projected,-1.) if alarm else projected))
        if enabled and alarm and travel>=MIN_TRAVEL:
            self.latched = True

        # Do not reintroduce thrust while the path constraint is active.
        trim = max(0.,float(delta@u)) if self.latched else 0.
        row.update(stop_alarm=alarm,stop_latched=self.latched,stop_body=j+1,
                   stop_peak_mm=float(projected[j]),stop_rate_mm_tick=float(rates[j]),
                   stop_distance_mm=float(x[j]),stop_trim_mm=1000.*trim)
        if self.latched:
            row.update(latched=True,trim_mm=row['trim_mm']+1000.*trim)
        return delta-u*trim if trim else delta


class Envelope:
    """Reduce the allowed forward velocity to zero over four physics ticks."""

    def __init__(self,cmd):
        self.axis = direction(cmd)[0]
        self.previous = cmd[:2].copy()
        self.velocity = 0.
        self.onset = None
        self.age = 0

    def advance(self,target,latched):
        step = float(self.axis@(target[:2]-self.previous))
        removed = 0.
        if latched and self.onset is None:
            self.onset = max(0.,self.velocity)
        if self.onset is not None:
            self.age += 1
            cap = self.onset*max(0.,1.-self.age/COAST)
            removed = max(0.,step-cap)
            # Retreat commands remain possible, including on the first tick.
            if removed:
                target = target.copy()
                target[:2] -= self.axis*removed
        self.previous = target[:2].copy()
        self.velocity = step-removed
        return target,1000.*removed


class BrakePath:
    """Mixin before focus_lab.arm.Active. Leave sensing cadence and lift height intact."""
    _brake = None

    def controlled(self,cmd,*args,policy,**kwargs):
        # A forced prefix replay may wrap the live policy in Fixed.
        self._brake = getattr(getattr(policy,'policy',policy),'stop',None)
        if self._brake is not None:
            self._envelope = Envelope(cmd)
        try:
            return super().controlled(cmd,*args,policy=policy,**kwargs)
        finally:
            self._brake = None

    def step(self,target,phase):
        if self._brake is not None and phase in ('push','lift'):
            target,removed = self._envelope.advance(target,self._brake.latched)
            if self._brake.latched:
                self.frames.setdefault('brake_path',[]).append(
                    [len(self.frames['phase']),*target,removed])
        return super().step(target,phase)


def reconstruct(cmd,first,requests,onset):
    """Recreate post-latch Cartesian setpoints. first and onset are global ticks."""
    from refine_lab.servo import ramp
    from pose_lab.protocol import path
    env = Envelope(cmd)
    current = desired = np.zeros(2)
    result = []
    end = int(HZ*cmd[4])
    n = round(HZ*(cmd[4]+.16))
    targets = path(cmd,np.arange(1,n+1,dtype=float)/HZ)
    for local,target in enumerate(targets):
        t = first+local
        desired = requests.get(t,desired)
        current = ramp(current,desired,end-local)
        target[:2] += current
        actual,removed = env.advance(target,t>=onset)
        if t>=onset:
            result.append([t,*actual,removed])
    return result


def verify_path(z,log):
    """Check every changed arm setpoint against saved servo requests and decisions."""
    expected = []
    index = 0
    for k,(events,cmd) in enumerate(zip(log['events'],z['actions'],strict=True)):
        requests = {}
        onset = None
        for e in events:
            tick = int(z['servo_ticks'][index])
            requests[tick] = z['servo_delta'][index]
            if e.get('stop_latched',False):
                if onset is None:
                    if not e['stop_alarm']:
                        raise ValueError('Brake without a visual warning')
                    onset = tick
            elif onset is not None:
                raise ValueError('Brake released before lift completed')
            index += 1
        if onset is not None:
            a,b = z['ticks'][k:k+2]
            first = int(a+np.flatnonzero(z['phase'][a:b]==2)[0])
            if not first<=onset<first+int(HZ*cmd[4]):
                raise ValueError('Brake outside push')
            expected.extend(reconstruct(cmd,first,requests,onset))
    if index!=len(z['servo_ticks']) or index!=len(z['servo_delta']):
        raise ValueError('Unassigned visual correction')
    actual = z.get('brake_path',[])
    if len(expected) or len(actual):
        if np.shape(actual)!=np.shape(expected) or not np.isfinite(actual).all():
            raise ValueError('Incomplete brake path')
        np.testing.assert_allclose(actual,expected,atol=1.e-8,rtol=0.)
    return expected
