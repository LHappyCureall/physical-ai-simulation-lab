"""V138. Combine drift geometry and a learned contact logit on fresh layouts."""
from argparse import ArgumentParser
import numpy as np
from scipy.optimize import minimize

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import contact,contact_fit,contact_model

REPORT = contact.ROOT/'fit.json'
EDGES = (0.,.01,.025,.05,.1,.2,.4,1.)


def logistic(x,y,ridge,*,positive=False):
    design = np.column_stack((np.ones(len(x)),x))
    penalty = np.r_[0.,np.full(x.shape[1],ridge)]
    if not (0.<y.sum()<len(x)) or not np.isfinite(x).all():
        raise ValueError('Unusable binary outcomes')
    def value(w):
        z = design@w
        loss = (np.logaddexp(0.,z)-y*z).sum()+.5*penalty@(w*w)
        grad = design.T@(contact.sigmoid(z)-y)+penalty*w
        return loss,grad
    bounds = [(None,None)]+[(0. if positive else None,None)]*x.shape[1]
    opt = minimize(value,np.zeros(design.shape[1]),jac=True,bounds=bounds,
                   method='L-BFGS-B',options=dict(ftol=1.e-12,gtol=1.e-10))
    if not opt.success:
        raise ValueError('Logistic fit did not converge')
    return opt.x


def fit(data,logits):
    x = data['x']
    labels = data['y'][:,30:].max(1)>20.
    train = data['subset']=='train'
    calibrate = data['subset']=='calibration'
    if set(data['group'][train]) & set(data['group'][calibrate]):
        raise ValueError('Leaking calibration layouts')
    geom = contact.physical(x[train])
    net = dict(mean=geom.mean(0),scale=np.maximum(geom.std(0),.001))
    z = np.clip((geom-net['mean'])/net['scale'],-4.,4.)
    net['weights'] = logistic(z,labels[train].astype(float),20.)
    scores = np.column_stack((logits[calibrate],contact.geometry_score(x[calibrate],net)))
    net['coef'] = logistic(scores,labels[calibrate].astype(float),1.,positive=True)
    return net


def metrics(prob,label):
    """Include empty bins and give each executed stroke equal weight."""
    if not len(prob):
        return dict(n=0)
    p,y = np.asarray(prob),np.asarray(label,dtype=float)
    if not np.isfinite(p).all() or np.any((p<0.)|(p>1.)):
        raise ValueError('Invalid event probability')
    bins = []
    ece = 0.
    for lo,hi in zip(EDGES,EDGES[1:]):
        take = (p>=lo)&((p<hi) if hi<1. else (p<=hi))
        n = int(take.sum())
        bins.append(dict(low=lo,high=hi,n=n,events=int(y[take].sum()),
                         mean=float(p[take].mean()) if n else None))
        ece += abs(float((p[take]-y[take]).sum()))
    pos = p[y==1]
    neg = p[y==0]
    auc = None
    if len(pos) and len(neg):
        auc = float(((pos[:,None]>neg)+.5*(pos[:,None]==neg)).mean())
    return dict(n=len(y),events=int(y.sum()),mean=float(p.mean()),brier=float(np.mean((p-y)**2)),
                nll=float(-np.log(np.maximum(1.e-12,np.where(y,p,1.-p))).mean()),
                ece=ece/len(y),auc=auc,bins=bins)


def evaluate(data,raw,net):
    x = data['x']
    labels = data['event']!='none'
    rows = {}
    for name in ('calibration','development'):
        take = data['subset']==name
        y = labels[take]
        base = contact.sigmoid(raw[take])
        calibrate = contact.calibrated(x[take],raw[take],net)
        branch = data['branch'][take]
        rows[name] = dict(layouts=len(set(data['group'][take])),
            raw=metrics(base,y),physical=metrics(contact.sigmoid(contact.geometry_score(x[take],net)),y),
            calibrated=metrics(calibrate,y),branch=metrics(calibrate[branch],y[branch]),
            constant=metrics(np.full(len(y),labels[data['subset']=='calibration'].mean()),y))
    return rows


def run(publish=False):
    source = read(contact_fit.REPORT)
    if (digest(contact_fit.TABLE)!=source['table'] or digest(contact.MODEL)!=source['weights']):
        raise ValueError('Wrong V137 weights or stroke table')
    with np.load(contact_fit.TABLE,allow_pickle=False) as src:
        data = {k:src[k] for k in src.files}
    raw = contact_model.decode(contact_model.load(),data['x'],data['base'])[1]
    net = fit(data,raw)
    if publish:
        if contact.RISK.exists() or REPORT.exists():
            raise FileExistsError('Use a clean destination for risk training')
        contact.ROOT.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(contact.RISK,**net)
    contact_fit.verify(contact.RISK,net)
    contact.load()
    report = dict(table=source['table'],model=source['weights'],weights=digest(contact.RISK),
                  mean=net['mean'].tolist(),scale=net['scale'].tolist(),
                  geometry=net['weights'].tolist(),combination=net['coef'].tolist(),
                  scores=evaluate(data,raw,net))
    if publish:
        save(REPORT,report)
    else:
        compare(report,read(REPORT),'V138 risk calibration')
    print('Calibration coefficients',report['combination'])
    for split,r in report['scores'].items():
        for name in ('raw','physical','calibrated','constant'):
            print(split,name,{k:v for k,v in r[name].items() if k!='bins'})
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
