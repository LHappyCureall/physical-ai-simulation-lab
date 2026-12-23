"""Fit a travel law from the V74 history. Never use V80 commands for fitting."""
from argparse import ArgumentParser
import numpy as np

from reach_lab import contact
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import robot,backward


def table(path):
    inputs = []
    with np.load(path,allow_pickle=False) as z:
        obs,u,y,tiles,count,props,train,keys = [z[k] for k in
            ('obs','commands','actual','tiles','count','props','train','key')]
    if set(keys[train]) & set(keys[~train]):
        raise ValueError('Layouts cross the training boundary')
    for i,s in enumerate(obs):
        cmd = u[i,0]
        direction = cmd[2:4]-cmd[:2]
        total = np.linalg.norm(direction)
        a = direction/total
        footprint = tiles[i,:count[i]]
        geometry = contact.frame(s,[footprint]*3)
        enter,leave = contact.intervals(geometry,cmd[None,:2],a[None])
        start = np.where(leave[0,0]>=0.,enter[0,0],np.inf).min()
        drive = total-start
        if start<.002 or not .002<=drive<=.125:
            continue
        lateral = (cmd[:2]-s[0,:2])@np.array([-a[1],a[0]])
        advance = (y[i,0,0,:2]-s[0,:2])@a
        x = backward.features(s,a[None],np.array([lateral]),np.array([drive]),*props[i,:2])
        inputs.append([*x[0],drive,advance,float(train[i])])
    return np.array(inputs).T


def fit(data):
    x,d,y,mask = data[:-3].T,data[-3],data[-2],data[-1].astype(bool)
    residual = y-d
    w = np.ones(mask.sum())
    for _ in range(8):
        basis = x[mask]
        weighted = basis.T*w
        beta = np.linalg.solve(weighted@basis+.35*np.eye(x.shape[1]),weighted@residual[mask])
        w = np.minimum(1.,.006/np.maximum(1.e-10,abs(residual[mask]-basis@beta)))
    pred = np.clip(d+x@beta,0.,1.30*d+.004)
    def errors(k):
        return dict(count=int(k.sum()),drive_mae_mm=float(1000*abs(d[k]-y[k]).mean()),
                    fitted_mae_mm=float(1000*abs(pred[k]-y[k]).mean()),
                    fitted_p95_mm=float(1000*np.percentile(abs(pred[k]-y[k]),95)))
    return beta,dict(train=errors(mask),hold=errors(~mask))


def run(publish):
    src = robot.v76.WORLD.parent/'windows.npz'
    if digest(src)!=read(src.with_suffix('.json'))['windows']:
        raise ValueError('Invalid V74 source')
    dest = robot.DRIVE
    log = dest.parent/'fit.json'
    beta,metrics = fit(table(src))
    if publish:
        if log.exists() or dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(exist_ok=True,parents=True)
        np.savez(dest,weights=beta)
        save(log,dict(**metrics,source=digest(src),weights=digest(dest)))
    else:
        np.testing.assert_allclose(beta,backward.load(),rtol=0,atol=1.e-9)
        compare(dict(**metrics,source=digest(src),weights=digest(dest)),read(log),'travel')
    print(metrics)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
