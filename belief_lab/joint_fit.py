"""V151. Learn the residual travel vector and identify a local two-axis response."""
from argparse import ArgumentParser

import numpy as np

from repeat_lab import lateral_data as data
from . import joint


def samples(cmd,plan,frames,start,reset,goal,states,begin):
    if plan['horizon']['body']!=0:
        return
    axes = np.stack(joint.lateral.prior.basis(cmd))
    prev = None
    guide = np.asarray(plan['predicted'][0])
    for t,pose,old,_ in frames:
        sample = joint.measure(pose,start,goal,cmd,guide,t,old,plan['estimated_friction'],
                               plan['estimated_mass'],prev)
        if np.isfinite(pose[0]).all():
            prev = t,pose[0,:2].copy()
        if sample is not None:
            # Only the training label reads the settled physical position.
            target = 1000.*axes@(states[-1,0,:2]-pose[0,:2])
            yield sample,target


def response(files):
    matrix,report = [],{}
    for group,skip,key,a,b,travel in (('brake',4,'second_xy','center','brake',.020),
                                     ('pivot',5,'third_xy','left','right',.008)):
        base = data.ARCHIVE/group/'branches'
        path = base/'audit.json'
        files[path.relative_to(data.ARCHIVE).as_posix()] = data.digest(path)
        fit,test = [],[]
        for row in data.read(path)['rows']:
            if not row['eligible']:
                continue
            src = base/row['split']/f"center-{row['case']:03d}.json"
            files[src.relative_to(data.ARCHIVE).as_posix()] = data.digest(src)
            center = data.read(src)
            if center['plans'][0]['horizon']['body']!=0:
                continue
            axes = np.stack(joint.lateral.prior.basis(center['actions'][0]))
            change = np.subtract(row[a][key],row[b][key])
            (test if row['case']==skip else fit).append(axes@change/travel)
        column = np.median(fit,axis=0)
        matrix.append(column)
        report[group] = dict(fit=len(fit),test=len(test),slope=column.tolist(),
                             test_mae=np.mean(np.abs(np.asarray(test)-column),axis=0).tolist())
    return np.stack(matrix,axis=1),report


def fit(rows):
    x,y = (np.stack([r[0][i] for r in rows]) for i in range(2))
    targets = np.stack([r[1] for r in rows])
    w = np.ones(len(rows))
    for _ in range(10):
        def estimate(f,axis):
            gram = f.T@(w[:,None]*f)+2.*np.eye(f.shape[1])
            return np.linalg.solve(gram,f.T@(w*targets[:,axis]))
        a,b = estimate(x,0),estimate(y,1)
        residual = np.c_[x@a,y@b]-targets
        w = np.minimum(1.,4./np.maximum(1.e-9,np.linalg.norm(residual,axis=1)))
    return np.r_[a,b]


def score(rows,coef):
    y = np.stack([r[1] for r in rows])
    gap = np.stack([r[0][2] for r in rows])
    guide = np.stack([r[0][3] for r in rows])
    pred = np.stack([joint.forecast(coef,r[0]) for r in rows])
    def metrics(xs):
        dist = np.linalg.norm(xs-y,axis=1)
        return dict(mae_mm=np.abs(xs-y).mean(0).tolist(),euclidean_mm=float(dist.mean()),
                    p95_mm=float(np.percentile(dist,95)))
    truth = gap[:,0]-y[:,0]
    under = gap[:,0]-pred[:,0]>10.
    return dict(samples=len(rows),learned=metrics(pred),guide=metrics(guide),stationary=metrics(0.),
                underpush=int((truth>10.).sum()),forecast=int(under.sum()),hits=int((under & (truth>10.)).sum()))


def train(publish=False):
    files = {}
    training = data.archive((*data.TRAIN,*data.HOLDOUT),files,samples)
    jac,source = response(files)
    coef = np.r_[fit(training),jac.ravel()]
    test = data.archive(('repeat',),files,samples)
    report = dict(files=files,training=score(training,coef),holdout=score(test,coef),response=source)
    data.verify(joint,coef,report,publish)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    train(**vars(parser.parse_args()))
