"""Learn physical radial travel remaining under a historical negative servo request."""
from argparse import ArgumentParser
import numpy as np

from brake_lab import stop
from . import early,lateral_data as data


def samples(cmd,plan,frames,start,reset,goal,states,begin):
    drift = np.linalg.norm(states[:,1:,:2]-states[0,1:,:2],axis=2)*1000.
    if drift[:begin+1].max()>20.:
        return
    hits = np.flatnonzero(drift[begin:].max(axis=1)>20.)
    crossing = int(hits[0]) if len(hits) else None
    observer = stop.Observer()
    u,_ = early.lateral.prior.basis(cmd)
    trace = []
    for tick,pose,_,request in frames:
        if crossing is not None and tick>=crossing:
            break
        x,_ = observer.update(pose,start,reset,cmd,tick)
        z = early.features(x,cmd,tick,plan['estimated_friction'])
        # Membership and labels are training-only. Features use no state or future command.
        decel = float(u@request)<-.0005
        y = drift[begin+tick:].max(0)-drift[begin+tick]
        trace.append((tick,x,z,decel,y))
    yield cmd,crossing,trace


def decelerating(rows):
    examples = [(z,y,x[:,2]) for _,_,trace in rows for _,x,z,decel,y in trace if decel]
    return tuple(map(np.concatenate,zip(*examples)))


def fit(rows):
    z,y,speed = decelerating(rows)
    # Upper expectile. Underestimates receive three times the cost of overshoots.
    w = np.zeros(z.shape[1])
    for _ in range(10):
        weight = np.where(z@w<y,3.,1.)
        w = np.linalg.solve(z.T@(weight[:,None]*z)+5.*np.eye(z.shape[1]),z.T@(weight*y))
    return w


def alarms(rows,coef,combined):
    leads = []
    misses = false = 0
    for cmd,crossing,trace in rows:
        for tick,x,z,_,_ in trace:
            peak = stop.predict(stop.load(),x).max()
            base = (.40*int(240.*cmd[4])<=tick and peak>=19.25 and
                    (x[:,2].max()>=.8 or x[:,1].max()>=19.))
            if base or (combined and early.warning(x,z,coef,cmd,tick)[0]):
                if crossing is None:
                    false += 1
                else:
                    leads.append(crossing-tick)
                break
        else:
            if crossing is not None:
                misses += 1
    return dict(early=len(leads),missed=misses,false_alarms=false,lead_ticks=leads,
                median_lead_ticks=float(np.median(leads)) if leads else None)


def score(rows,coef):
    z,y,speed = decelerating(rows)
    out = np.clip(z@coef,0.,25.)
    def summarize(active):
        return dict(samples=int(active.sum()),mae_mm=float(abs(out-y)[active].mean()),
                    zero_mae_mm=float(y[active].mean()),undershot_2mm=int((out[active]+2.<y[active]).sum()))
    return dict(strokes=len(rows),decelerating=summarize(speed>=0.),outward=summarize(speed>=.8),
                base=alarms(rows,coef,False),combined=alarms(rows,coef,True))


def train(publish=False):
    files = {}
    train = data.archive(data.TRAIN,files,samples)
    coef = fit(train)
    held = data.archive(data.HOLDOUT,files,samples)
    report = dict(files=files,training=score(train,coef),holdout=score(held,coef),
                  base_sha256=data.digest(stop.WEIGHTS))
    data.verify(early,coef,report,publish)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    train(**vars(parser.parse_args()))
