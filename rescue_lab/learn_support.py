"""Family-held-out evaluation of the corrected V108 feasibility labels."""
import numpy as np

from anchor_lab.learn_support import fit,logistic,stats
from . import learn

GROUPS = ('margins','sweep','combined','geometry')


def train_one(x,y,index,group):
    mask = np.ones(x.shape[1],dtype=bool)
    if group=='margins':
        mask = np.isin(learn.SUPPORT,('best_gap','second_gap','first_rank','rank_share',
                                      'competitive','close_learned'))
    if group=='sweep':
        mask[:-len(learn.SWEEP)] = False
    if group=='geometry':
        mask[-len(learn.SWEEP):] = False
    x = x*mask
    out = np.zeros(len(x))
    for k in range(5):
        valid = index%5==k
        out[valid] = learn.logit(fit(x[~valid],y[~valid]),x[valid])
    # Estimate a signed slope against cross-fitted logits. A zero coefficient
    # means no evidence beyond the intercept, and polarity is learned.
    cal = logistic(out[:,None],y,np.array([6.,.05]),np.zeros(2))
    prob = np.exp(-np.logaddexp(0.,-out*cal[0]-cal[1]))
    cutoff = np.quantile(prob,np.clip(1.-y.mean(),.15,.35))
    net = dict(**fit(x,y),calibration=cal,cutoff=np.array([cutoff]))
    return net,stats(y,prob,cutoff,y.mean())


def select(x,y,index):
    candidates = {g:train_one(x,y,index,g) for g in GROUPS}
    picked = min(GROUPS,key=lambda g:candidates[g][1]['brier'])
    return candidates[picked][0],picked,{g:r for g,(_,r) in candidates.items()}


def train(rows):
    """Validation holds out one family across all source generations per fold."""
    x = np.vstack([r[1] for r in rows])
    y = np.array([r[2] for r in rows],dtype=float)
    index = np.array([r[0][2] for r in rows])
    family = np.array([r[0][1] for r in rows])
    if len({r[0] for r in rows})!=len(rows):
        raise ValueError('Repeated source label')
    oof = np.zeros(len(x))
    cut = np.zeros(len(x))
    priors = np.zeros(len(x))
    families = {}
    for s in sorted(set(family.tolist())):
        val = family==s
        net,name,_ = select(x[~val],y[~val],index[~val])
        p = learn.probability(net,x[val])
        oof[val] = p
        priors[val] = y[~val].mean()
        cut[val] = learn.threshold(net)
        families[s] = dict(group=name,**stats(y[val],p,cut[val],priors[val]))
    net,name,cv = select(x,y,index)
    prior = float(y.mean())
    report = dict(group=name,cutoff=learn.threshold(net),base_rate=prior,
                  calibration=net['calibration'].tolist(),selection=cv,families=families,
                  crossfit=stats(y,oof,cut,priors),
                  fit=stats(y,learn.probability(net,x),learn.threshold(net),prior),
                  cases=[dict(source=k[0],split=k[1],case=k[2],label=bool(label),
                              probability=float(p),cutoff=float(t))
                         for (k,_,label),p,t in zip(rows,oof,cut,strict=True)])
    return net,report
