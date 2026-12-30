"""Estimate signed remaining lateral travel on executed target pushes."""
from argparse import ArgumentParser
import numpy as np
from . import lateral, lateral_data as data


def samples(cmd,plan,frames,start,reset,goal,states,begin):
    if plan['horizon']['body']:
        return
    prev = None
    axis = lateral.prior.basis(cmd)[1]
    guide = np.asarray(plan['predicted'][0])
    for t,pose,old,_ in frames:
        obs = lateral.features(pose,start,goal,cmd,guide,t,old,plan['estimated_friction'],prev)
        if np.isfinite(pose[0]).all():
            prev = t,pose[0,:2].copy()
        if obs is None:
            continue
        z,gap,progress,distance,nominal = obs
        if progress<2. or not 8.<distance<70.:
            continue
        # Use the settled state only as a training target, never in the controller.
        y = 1000.*axis@(states[-1,0,:2]-pose[0,:2])
        yield z,float(y),gap,nominal


def fit(rows):
    x = np.stack([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    weights = np.ones(len(rows))
    for _ in range(10):
        coef = np.linalg.solve(x.T@(weights[:,None]*x)+4.*np.eye(x.shape[1]),x.T@(weights*y))
        weights = np.minimum(1.,3./np.maximum(abs(y-x@coef),1.e-9))
    return coef


def score(rows,w):
    y,gap,nominal = np.array([r[1:] for r in rows]).T
    pred = np.array([lateral.predict(w,r[0]) for r in rows])
    active = abs(gap-pred)>6.
    return dict(samples=len(rows),mae_mm=float(abs(y-pred).mean()),
                p95_mm=float(np.percentile(abs(y-pred),95)),
                no_motion_mae_mm=float(abs(y).mean()),guide_mae_mm=float(abs(y-nominal).mean()),
                large_forecast=int(active.sum()),
                sign_matches=int(((gap-pred)*(gap-y)>0.)[active].sum()))


def train(publish=False):
    files = {}
    train = data.archive(data.TRAIN,files,samples)
    coef = fit(train)
    held = data.archive(data.HOLDOUT,files,samples)
    report = dict(files=files,training=score(train,coef),holdout=score(held,coef),
                  gain_sha256=data.digest(lateral.prior.MODEL))
    data.verify(lateral,coef,report,publish)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    train(**vars(parser.parse_args()))
