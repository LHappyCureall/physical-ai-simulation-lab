"""Fit a regularized classifier and calibrate using only out-of-fold training scores."""
import numpy as np

from . import learn


def logistic(x,y,penalty,prior):
    x = np.column_stack((x,np.ones(len(x))))
    w = np.array(prior,dtype=float)
    for _ in range(25):
        p = np.exp(-np.logaddexp(0.,-x@w))
        h = x.T@((p*(1.-p))[:,None]*x)+np.diag(penalty)
        delta = np.linalg.solve(h,x.T@(p-y)+penalty*(w-prior))
        w -= delta
        if np.max(abs(delta))<1.e-10:
            break
    return w


def fit(x,y):
    center,scale = x.mean(0),np.maximum(x.std(0),.15)
    penalty = np.r_[np.full(x.shape[1],32.),.25]
    w = logistic((x-center)/scale,y,penalty,np.zeros(len(penalty)))
    w[:-1] /= scale
    w[-1] -= w[:-1]@center
    return dict(support_w=w)


def stats(y,p,cut,prior):
    low = p<cut
    pos = p[y==1]
    neg = p[y==0]
    d = pos[:,None]-neg
    return dict(n=len(y),supported=int(y.sum()),mean=float(p.mean()),
                brier=float(np.mean((y-p)**2)),constant_brier=float(np.mean((y-prior)**2)),
                auc=float(np.mean((d>0.)+.5*(d==0.))) if d.size else None,
                low=int(low.sum()),unsupported_low=int(np.sum(low & (y==0))),
                unsupported_high=int(np.sum(~low & (y==0))))


def train(rows):
    x = np.vstack([r[1] for r in rows])
    y = np.array([r[2] for r in rows],dtype=float)
    indices = np.array([r[0][2] for r in rows])
    valid = indices>=22
    fit_ids = ~valid
    # Predict each training layout without any layout at its index in any family.
    logits = np.zeros(len(rows))
    for f in range(5):
        mask = (indices%5==f)&fit_ids
        keep = ~mask&fit_ids
        logits[mask] = learn.logit(fit(x[keep],y[keep]),x[mask])
    training = y[fit_ids]
    prior = float(training.mean())
    params = logistic(logits[fit_ids,None],training,np.array([4.,1.]),np.array([1.,0.]))
    params[0] = np.clip(params[0],.20,2.)
    oof = np.exp(-np.logaddexp(0.,-params[0]*logits[fit_ids]-params[1]))
    # Match the training prevalence of unavailable actions to the lower tail.
    cut = float(np.quantile(oof,np.clip(1.-prior,.15,.40)))
    net = dict(**fit(x[fit_ids],training),calibration=params,cutoff=np.array([cut]))
    pred = learn.probability(net,x)
    report = dict(calibration=params.tolist(),cutoff=cut,base_rate=prior,
                  crossfit=stats(training,oof,cut,prior),
                  fit=stats(training,pred[fit_ids],cut,prior),
                  held_out=stats(y[valid],pred[valid],cut,prior))
    return net,report
