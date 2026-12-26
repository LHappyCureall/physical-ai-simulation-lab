"""V89. Separate contact probability from conditional displacement and drift risk."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from recovery_lab import impact,safety
from . import robot


def expand(x):
    # Peak solver demand, sweep length, clearance proxy, lever arm and probe response.
    pairs = [(1,1),(1,3),(1,5),(1,7),(1,10),(3,4),(5,7),(5,10),(6,7),(5,15)]
    return np.column_stack([x]+[x[:,i]*x[:,j] for i,j in pairs])


def logistic(z):
    return 1./(1.+np.exp(-np.clip(z,-32.,32.)))


def binary(x,y,scale):
    w = np.zeros(x.shape[1])
    d = np.eye(len(w))*scale
    d[0,0] = .03
    for _ in range(18):
        p = logistic(x@w)
        h = x.T@(x*(p*(1.-p))[:,None])+d
        update = np.linalg.solve(h,x.T@(p-y)+d@w)
        w -= update/max(1.,np.linalg.norm(update)/2.)
    return w


def fit(rows):
    x = expand(np.stack([r['x'] for r in rows]))
    c = np.array([r['contact'] for r in rows],bool)
    y = np.array([r['breach'] for r in rows],float)
    drift = np.array([r['peak_mm'] for r in rows],float)
    if not np.array_equal(y,drift>20.) or not np.isfinite(x).all():
        raise ValueError('Inconsistent outcome')
    heads = [binary(x,c.astype(float),2.)]
    for group in (~c,c):
        if not (np.any(y[group]) and np.any(y[group]==0)):
            raise ValueError('Missing conditional class')
        a = x[group]
        heads.append(binary(a,y[group],5.))
        # Bound the leverage of a rare distant slide while retaining a metric head.
        heads.append(np.linalg.solve(a.T@a+4.*np.eye(x.shape[1]),a.T@drift[group].clip(max=60.)))
    return np.stack(heads,axis=1)


def load(path=robot.RISK):
    with np.load(path,allow_pickle=False) as z:
        w = z['weights']
        if (list(z['fields'])!=list(safety.FIELDS) or not np.isfinite(w).all()
                or w.shape!=(len(safety.FIELDS)+10,5)):
            raise ValueError('Incorrect V89 checkpoint')
    return w


def estimate(w,x):
    contact,p0,d0,p1,d1 = (expand(x)@w).T
    c = logistic(contact)
    p = (1.-c)*logistic(p0)+c*logistic(p1)
    drift = (1.-c)*np.clip(d0,0.,60.)+c*np.clip(d1,0.,60.)
    return np.column_stack((c,p,drift))


def predict(net,pool,observed,origin,goal,mu,mass):
    return estimate(net,safety.features(pool,observed,origin,goal,mu,mass))


def metrics(w,rows):
    x = np.stack([r['x'] for r in rows])
    c,y,d = np.array([[r['contact'],r['breach'],r['peak_mm']] for r in rows],float).T
    contact,p,drift = estimate(w,x).T
    prev = logistic(x@safety.load())
    def classify(score):
        return dict(brier=float(np.mean((score-y)**2)),
                    warnings=int((score>=.2).sum()),caught=int((y*(score>=.2)).sum()),
                    missed=int((y*(score<.2)).sum()))
    return dict(actions=len(rows),contacts=int(c.sum()),breaches=int(y.sum()),
                contact_brier=float(np.mean((contact-c)**2)),
                drift_mae_mm=float(np.mean(abs(drift-d))),v85=classify(prev),v89=classify(p))


def audit(publish=False):
    path = robot.RISK
    report = path.parent/'fit.json'
    if publish and (path.exists() or report.exists()):
        raise FileExistsError('Refusing to overwrite V89')
    train,sources = [],{}
    for cohort in (*impact.TRAIN,robot.v84):
        rows,sources[cohort.ROOT.name] = impact.collect(cohort)
        train.extend(rows)
    w = fit(train)
    held,sources['recovery'] = impact.collect(robot.v88)
    if len(train)!=1490 or len(held)!=210:
        raise ValueError('Wrong V89 split')
    if publish:
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,weights=w,fields=safety.FIELDS)
    np.testing.assert_allclose(w,load(),rtol=0.,atol=1.e-9)
    results = dict(train=metrics(w,train),hold=metrics(w,held),source=sources,
                   checkpoint=digest(path),holdout='V88',warning=.20)
    if publish:
        save(report,results)
    else:
        compare(results,read(report),'V89 risk fit')
    print(results['train'],results['hold'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
