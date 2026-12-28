"""Pessimistic Monte Carlo action values and out-of-fold preference targets."""
import numpy as np

from vector_lab.train import batch
from . import learn


ALPHA = .15
RIDGE = 14.
FOLDS = 5


def differences(x,y,z):
    """Unlabeled probes for a conservative penalty. None is treated as an executed transition."""
    flip = y.copy()
    flip[:,0] = 1.-flip[:,0]
    turn = np.array([0.,.70,-.60,.0])
    drive = np.array([0.,.0,.0,.80])
    return np.stack([learn.basis(x,a)-z for a in (y,flip,y+turn,y-turn,y+drive,y-drive)],axis=1)


def conservative(delta,w):
    """Log-mean-exp of perturbed Q minus observed Q, with exact gradient and curvature."""
    logits = delta@w
    den = np.logaddexp.reduce(logits,axis=1)
    p = np.exp(logits-den[:,None])
    v = (delta*p[:,:,None]).reshape(-1,len(w))
    means = v.reshape(delta.shape).sum(1)
    h = v.T@delta.reshape(v.shape)-means.T@means
    return float(np.sum(den-np.log(delta.shape[1]))),means.sum(0),h


def fit(rows):
    x,y,r = batch(rows)
    z = learn.basis(x,y)
    penalty = np.full(z.shape[1],RIDGE)
    penalty[0] = .25
    metric = z.T@z+np.diag(penalty)
    covariance = np.linalg.inv(metric)
    rhs = z.T@r
    w = covariance@rhs
    probes = differences(x,y,z)
    for _ in range(6):
        _,g,h = conservative(probes,w)
        step = np.linalg.solve(metric+ALPHA*h,metric@w-rhs+ALPHA*g)
        w -= step
        if np.max(abs(step))<1.e-9:
            break
    return dict(critic=w,covariance=covariance)


def targets(rows,pairs):
    """Both arms, original rollout and all replays for a layout stay together."""
    x,y,r = batch([t for pair in pairs for t in pair])
    if not all(a.layout==b.layout and np.array_equal(a.x,b.x) for a,b in pairs):
        raise ValueError('Unmatched pairs')
    folds = np.array([a.layout[2]%FOLDS for pair in pairs for a in pair])
    q = np.empty_like(r)
    for f in range(FOLDS):
        sel = folds==f
        if not sel.any():
            continue
        net = fit([a for a in rows if a.layout[2]%FOLDS!=f])
        q[sel] = learn.value(net,x[sel],y[sel])[0]
    # Penalize high leverage and shrink uncertain measured differences toward the critic.
    gap = np.diff(r.reshape(-1,2),axis=1).ravel()
    diff = np.diff(q.reshape(-1,2),axis=1).ravel()
    advantage = .55*gap+.45*diff
    preferred = np.exp(-np.logaddexp(0.,-advantage/.45))
    report = dict(n=len(pairs),higher=int(np.sum(gap*diff>0.)),rmse=float(np.mean((q-r)**2)**.5),
                  critic_alternative=int((diff>0.).sum()),teacher_alternative=int((preferred>.5).sum()),
                  measured_gap=gap.tolist(),pessimistic_gap=diff.tolist(),p_alternative=preferred.tolist())
    return preferred,report
