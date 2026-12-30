"""Bootstrap a paired offline action-value update on executed V153 interventions."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import branches,returns as model

SOURCE = branches.ROOT/'audit.json'
REPORT = model.ROOT/'fit.json'
SEED = 156009


def data(rows,k,held):
    pairs = [r for r in rows if r['eligible'] and r['holdout']==held and r['push']==k]
    if not pairs or any((r['source'] in branches.HOLDOUT)!=held for r in pairs):
        raise ValueError('Missing pairs or leakage across layouts')
    x = np.array([[a['x'] for a in r['arms']] for r in pairs])
    y = np.array([[a['value'] for a in r['arms']] for r in pairs])
    if not np.all(x[:,:,0]==6-k) or not np.isfinite(y).all():
        raise ValueError('Invalid target or horizon')
    X = model.design(x.reshape(-1,65)).reshape(len(x),2,-1)
    return pairs,X[:,1]-X[:,0],y[:,1]-y[:,0]


def fit(rows):
    # A paired difference removes the shared prefix. Resample whole decisions
    # and keep both arms together for every bootstrap replicate.
    rng = np.random.default_rng(SEED)
    weights = []
    details = []
    for k in (2,3):
        _,x,y = data(rows,k,False)
        if len(y)<6:
            raise ValueError('Too few verified decisions')
        bag = rng.integers(0,len(y),size=(model.MEMBERS,len(y)))
        w = np.stack([np.linalg.solve(x[i].T@x[i]+2.*np.eye(model.D),x[i].T@y[i]) for i in bag])
        weights.append(w)
        for held in (False,True):
            group,X,Y = data(rows,k,held)
            scores = X@w.T
            for r,row,delta in zip(group,scores,Y,strict=True):
                mu,sd = float(row.mean()),float(row.std())
                # Standalone choice between two arms, before any online MPC costs.
                use = int(mu>1.28*sd+.03)
                details.append(dict(push=k,source=r['source'],holdout=held,mean=mu,sd=sd,
                    actual=float(delta),choice=use,greedy=int(mu>0.),
                    baseline=r['arms'][0]['success'],selected=r['arms'][use]['success']))
    return np.stack(weights),details


def run(publish=False):
    report = read(SOURCE)
    weights,details = fit(report['rows'])
    result = dict(seed=SEED,source=digest(SOURCE),rows=details)
    if publish:
        model.ROOT.mkdir(parents=True,exist_ok=True)
        if REPORT.exists() or model.WEIGHTS.exists():
            raise FileExistsError(REPORT)
        np.savez_compressed(model.WEIGHTS,weights=weights)
        save(REPORT,dict(**result,weights=digest(model.WEIGHTS)))
    else:
        np.testing.assert_allclose(model.load(),weights,rtol=0.,atol=1.e-9)
        compare(dict(**result,weights=digest(model.WEIGHTS)),read(REPORT),'Paired returns')
    for held in (False,True):
        z = [d for d in details if d['holdout']==held]
        print('Held',held,len(z),{k:sum(r[k] for r in z) for k in ('greedy','choice','baseline','selected')})


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
