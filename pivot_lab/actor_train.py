"""V134. Continual offline policy improvement from third-push intervention groups."""
from argparse import ArgumentParser

import numpy as np

from focus_lab import learn, robot as history
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import actor, branches

NAMES = ('center','right','left')
WAVES = ((0,1),(2,3),(4,))
KL = .18
L2 = .018
STEPS = 80
RATE = .7


def reward(record):
    """A realized return for one third action followed by V132 until termination."""
    d, p, n = record['miss_mm'],record['peak_mm'],record['strokes']
    if (not record['applied'] or not 0.<=d<np.inf or not 0.<=p<np.inf
            or not 1<=n<=5 or record['success']!=(d<=10. and p<=20.)):
        raise ValueError('Inconsistent physical return')
    return (float(record['success'])-float(p>20.)-.5*min(d/50.,1.)
            -.35*min(p/25.,1.)-.03*n)


def archive():
    path = branches.ROOT/'audit.json'
    audit = read(path)
    rows = audit['rows']
    expected = [(s,k,i) for s in history.FAMILIES for k,i in enumerate(branches.schedule(s))]
    if [(r['split'], r['case'], r['source']) for r in rows]!=expected or len(rows)!=24:
        raise ValueError('Wrong intervention roster')
    if not np.array_equal([branches.OFFSETS[k] for k in NAMES],actor.OFFSETS):
        raise ValueError('Wrong endpoint offsets')
    groups = []
    for row in rows:
        s,k,i = row['split'],row['case'],row['source']
        z,log,hashes = branches.source(s,i)
        initial, current, goal, u = z['observed'][0],z['observed'][2],z['goal'],z['actions'][2]
        p = log['plans'][2]
        if p['horizon']['body']!=0 or not np.array_equal(u,p['commands'][0]):
            raise ValueError('Expected a measured target command')
        cols = actor.context(current,initial,goal,p['estimated_friction'],u[None])[0]
        actions = []
        for name in NAMES:
            rec = row[name]
            book = branches.ROOT/s/f'{name}-{k:03d}.json'
            meta = read(book)
            data = book.with_suffix('.npz')
            request = branches.variant(u,branches.OFFSETS[name])
            if (meta['source_hashes']!=hashes or meta['source']!=i or meta['case']!=k
                    or meta['split']!=s or meta['mode']!=name or not np.array_equal(request,meta['request'])):
                raise ValueError('Wrong V133 action or prefix')
            fingerprints = [digest(data),digest(book)]
            if fingerprints!=[audit['files'][p.relative_to(branches.ROOT).as_posix()] for p in (data,book)]:
                raise ValueError('V133 branch changed after physical audit')
            val = None
            if rec['applied']:
                np.testing.assert_array_equal(request,meta['actions'][0])
                val = reward(rec)
            actions.append(dict(mode=name,applied=rec['applied'],reward=val,
                                success=rec['success'],breach=rec['peak_mm']>20.,
                                hashes=fingerprints))
        complete = all(a['applied'] for a in actions)
        if complete!=row['eligible']:
            raise ValueError('Wrong eligibility')
        groups.append(dict(split=s,case=k,source=i,hashes=hashes,complete=complete,
                           features=cols.tolist(),actions=actions))
    return groups,dict(branches=digest(path),parent=digest(learn.MODEL))


def objective(weights, design, returns):
    """Exact gradient over all observed actions in each common physical context."""
    p = actor.policy(weights,design)
    ratio = np.log(p/actor.PRIOR)
    q = returns-KL*ratio
    expected = (p*q).sum(1,keepdims=True)
    grad = ((p*(q-expected))[...,None]*design).sum(axis=1).mean(axis=0)-L2*weights
    return float(expected.mean()-.5*L2*(weights@weights)),grad


def calibration(features, weights):
    # Cover nearby contacts and their physical mirror. Distances are feature-space only.
    flipped = features.copy()
    flipped[:,:actor.ODD] *= -1
    bank = np.vstack((features,flipped))
    d = np.linalg.norm(features[:,None]-bank,axis=2)
    i = np.arange(len(features))
    d[i,i] = d[i,i+len(features)] = np.inf
    radius = float(np.clip(np.percentile(d.min(axis=1),95),.5,2.))
    return dict(weights=weights, bank=bank, radius=radius)


def arrays(groups):
    x = np.array([g['features'] for g in groups],dtype=float)
    y = np.array([[a['reward'] for a in g['actions']] for g in groups],dtype=float)
    if not len(groups) or not np.isfinite(x).all() or not np.isfinite(y).all() or y.shape!=(len(x),3):
        raise ValueError('Need complete measured interventions')
    return x,y


def optimize(groups):
    """Revisit all earlier measured returns with each new batch."""
    w = np.zeros(actor.N_FEATURES)
    replay, rounds = [], []
    for wave in WAVES:
        new = [g for g in groups if g['case'] in wave and g['complete']]
        if not new:
            raise ValueError('No complete intervention in this wave')
        replay.extend(new)
        x,y = arrays(replay)
        design = actor.design(x)
        start = objective(w,design,y)[0]
        for _ in range(STEPS):
            _,grad = objective(w,design,y)
            w = w+RATE*grad
        final = objective(w,design,y)[0]
        if not np.isfinite(final) or final<start-1.e-10:
            raise ValueError('Unstable actor update')
        rounds.append(dict(arrivals=len(new),previous=len(replay)-len(new),
                           objective_before=start,objective_after=final,weights=w.tolist()))
    return calibration(x,w),rounds


def evaluate(net, groups):
    if not groups:
        return dict(groups=0)
    x,y = arrays(groups)
    pick,p,d = actor.choose(net,x)
    def collect(indices):
        labels = [g['actions'][i] for g,i in zip(groups,indices,strict=True)]
        return dict(successes=sum(a['success'] for a in labels),
                    breaches=sum(a['breach'] for a in labels),
                    mean_return=float(np.mean([a['reward'] for a in labels])))
    return dict(groups=len(groups), center=collect([0]*len(groups)), chosen=collect(pick),
                moved=int(np.count_nonzero(pick)),
                selection=[dict(split=g['split'],case=g['case'],choice=NAMES[i],
                                probability=q.tolist(),distance=float(v))
                           for g,i,q,v in zip(groups,pick,p,d,strict=True)])


def retention(report):
    if report['groups']!=len(history.FAMILIES):
        return False
    a, b = report['center'],report['chosen']
    return (b['successes']>=a['successes'] and b['breaches']<=a['breaches']
            and b['mean_return']>=a['mean_return']-1.e-10)


def train(publish=False):
    if publish and actor.ROOT.exists():
        raise FileExistsError(actor.ROOT)
    groups,hashes = archive()
    net,rounds = optimize(groups)
    fit = evaluate(net,[g for g in groups if g['case']<5 and g['complete']])
    test = evaluate(net,[g for g in groups if g['case']==5 and g['complete']])
    # A failed retention check blocks deployment. Keep the frozen challenger for comparison.
    if publish:
        actor.ROOT.mkdir(parents=True)
        np.savez(actor.MODEL,**net,prior=actor.PRIOR,offsets=actor.OFFSETS)
    for name,value in actor.load().items():
        np.testing.assert_allclose(value,net[name],atol=1.e-12,rtol=0.)
    hashes['weights'] = digest(actor.MODEL)
    receipt = dict(retained=retention(test),hashes=hashes,
                   hyperparameters=dict(rate=RATE,steps=STEPS,l2=L2,kl=KL,
                       prior=actor.PRIOR.tolist(),offsets_mm=actor.OFFSETS.tolist(),
                       waves=[list(g) for g in WAVES],max_proposals=actor.LIMIT),
                   groups=groups,rounds=rounds,fit=fit,holdout=test,radius=net['radius'])
    path = actor.ROOT/'training.json'
    if publish:
        save(path,receipt)
    else:
        compare(receipt,read(path),'V134 policy update')
    for label in ('fit','holdout'):
        print(label,{k:v for k,v in receipt[label].items() if k!='selection'})
    print('retained',receipt['retained'],'radius',receipt['radius'],'weights',hashes['weights'])
    return receipt


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
