"""V174. Identify lateral response on executed contacts and audit physical alternatives."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from . import side

ARCHIVE = side.ROOT.parents[1]


def load(path,files,k=None):
    for ext in ('.npz','.json'):
        name = path.with_suffix(ext)
        files[name.relative_to(ARCHIVE).as_posix()] = digest(name)
    plans = read(path.with_suffix('.json'))['plans']
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:
        obs,goal,ticks,moves,state = (z[a] for a in ('observed','goal','ticks','actions','state'))
    rows = []
    for i in range(1,len(moves)):
        if k is not None and k!=i:
            continue
        if plans[i]['horizon']['body']!=0:
            continue
        np.testing.assert_array_equal(plans[i]['commands'][0],moves[i])
        f,u,v,frame = side.features(obs[i],obs[0],goal,plans[i]['estimated_friction'],moves[i:i+1])
        displacement = 1000.*(state[ticks[i+1],0,:2]-obs[i,0,:2])
        basis = np.stack((u[0],v[0]))
        rows.append((f[0],basis@displacement,basis@frame.T,
                     1000.*frame@(goal-obs[i,0,:2]),i+1))
    return rows


def historical(archives,files):
    rows = []
    for version in archives:
        paths = sorted((ARCHIVE/version/'paired').glob('*/full-*.npz'))
        if len(paths)!=108:
            raise ValueError(version)
        for path in paths:
            rows.extend(load(path,files))
    return arrays(rows)


def arrays(rows):
    X,Y,R,D,K = map(np.stack,zip(*rows,strict=True))
    if not all(np.isfinite(a).all() for a in (X,Y,R,D)):
        raise ValueError('Nonfinite executed response')
    return X,Y,R,D,K


def solve(train,ridge):
    X,Y,*_ = train
    w = np.ones(len(X))
    for _ in range(10):
        inverse = np.linalg.inv(X.T@(w[:,None]*X)+ridge*np.eye(X.shape[1]))
        beta = inverse@X.T@(w[:,None]*Y)
        w = np.minimum(1.,10./np.maximum(np.linalg.norm(Y-X@beta,axis=1),1.e-9))
    lev = np.sum((X@inverse)*X,axis=1)
    return dict(beta=beta,inverse=inverse,limit=np.quantile(lev,.975))


def stats(net,data):
    X,Y,R,D,K = data
    pred = X@net['beta']
    actual = np.einsum('ij,ijk->ik',Y,R)
    fitted = np.einsum('ij,ijk->ik',pred,R)
    supported = np.sum((X@net['inverse'])*X,axis=1)<=net['limit']
    projected = np.einsum('i,ij->ij',pred[:,0],R[:,0])
    def report(idx):
        if not idx.any():
            return dict(n=0)
        real = actual[idx]
        def error(p):
            return float(np.mean(abs(real[:,1]-p[idx,1])))
        return dict(n=int(idx.sum()),lateral_mae_mm=error(fitted),along_mae_mm=float(
            np.mean(abs(real[:,0]-fitted[idx,0]))),straight_mae_mm=error(projected),
            static_mae_mm=error(np.zeros_like(fitted)))
    return dict(all=report(K>=2),supported=report(supported),
                recovery=report((K>=3)&(abs(D[:,1])>6.)&(np.linalg.norm(D,axis=1)<90.)&supported))


def record(report,path,publish):
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,report)
    else:
        compare(report,read(path),'V174 '+path.stem)


def fit(publish):
    files = {}
    train = historical(('belief','steady','choice','evidence'),files)
    valid = historical(('carry',),files)
    trials = []
    for ridge in (.5,2.,8.,32.,128.):
        net = solve(train,ridge)
        r = stats(net,valid)['all']
        trials.append(dict(ridge=ridge,loss=r['lateral_mae_mm']+.5*r['along_mae_mm']))
    best = min(trials,key=lambda r:r['loss'])['ridge']
    net = solve(train,best)
    test = historical(('pulse',),files)
    if publish:
        side.ROOT.mkdir(parents=True,exist_ok=True)
        with side.WEIGHTS.open('xb') as f:
            np.savez(f,**net)
    for k,v in side.load().items():
        np.testing.assert_allclose(v,net[k],rtol=1.e-8,atol=1.e-9)
    report = dict(files=files,trials=trials,ridge=best,sha256=digest(side.WEIGHTS),
                  train=stats(net,train),validation=stats(net,valid),historical=stats(net,test))
    record(report,side.ROOT/'fit.json',publish)
    print(best,report['train']['all'],report['historical'])


def audit(publish):
    files,rows,choices = {},[],[]
    path = side.ROOT.parent/'branches'
    for r in read(path/'audit.json')['rows']:
        if not r['eligible'] or r['arms'][0]['body']!=0:
            continue
        a,b = [load(path/r['split']/f"full-{2*r['index']+j:03d}",files,2)[0] for j in (0,1)]
        rows.extend([a,b])
        X,Y,R,D,_ = arrays([a,b])
        np.testing.assert_array_equal(D[0],D[1])
        def penalty(y):
            g = D-np.einsum('ij,ijk->ik',y,R)
            return np.linalg.norm(g,axis=1)+.35*abs(g[:,1])
        chosen = int(penalty(X@side.load()['beta']).argmin())
        loss = penalty(Y)
        choices.append(dict(scene=r['split'],source=r['source'],repeat=r['repeat'],
                            chosen=chosen,regret_mm=float(loss[chosen]-loss.min()),
                            change_mm=float(loss[0]-loss[chosen])))
    groups = {(c['scene'],c['source']) for c in choices}
    report = dict(files=files,branch_digest=digest(path/'audit.json'),metrics=stats(side.load(),arrays(rows)),
                  starts=len(groups),choices=choices,switches=sum(c['chosen'] for c in choices),
                  mean_change_mm=float(np.mean([c['change_mm'] for c in choices])))
    record(report,side.ROOT/'branches.json',publish)
    print(len(groups),len(choices),report['switches'],report['mean_change_mm'],report['metrics'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--audit',action='store_true')
    args = cli.parse_args()
    (audit if args.audit else fit)(args.publish)
