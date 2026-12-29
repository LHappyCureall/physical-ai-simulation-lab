"""Train the V137 stroke model on executed historical actions, one thread."""
from argparse import ArgumentParser
from collections import Counter
import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from .contact_data import records,TIMES,STAGES
from . import contact_model as model

TABLE = model.ROOT/'strokes.npz'
REPORT = model.ROOT/'fit.json'
SPLITS = ('train','calibration','development')
ROUNDS = 40
SEED = 137145


def dataset(rows):
    inputs,base,truth,info = [],[],[],[]
    for args,displacement,peaks,meta in rows:
        x,y = model.features(*args)
        inputs.append(x[0])
        base.append(y[0])
        truth.append(np.r_[displacement.ravel(),peaks])
        info.append(meta)
    data = dict(x=np.array(inputs),base=np.array(base),y=np.array(truth))
    for k in ('group','source','stroke','branch','subset','event'):
        data[k] = np.asarray([r[k] if r[k] is not None else 'none' for r in info])
    if not np.array_equal(data['y'][:,30:].max(1)>20.,data['event']!='none'):
        raise ValueError('Inconsistent breach annotation')
    return data


def initialize(dim,seed):
    rng = np.random.default_rng(seed)
    layers = [dim,model.WIDTH,model.WIDTH,35]
    params = {}
    for i,(a,b) in enumerate(zip(layers,layers[1:]),1):
        params['W'+str(i)] = rng.normal(0.,np.sqrt(1./a),(a,b))
        params['b'+str(i)] = np.zeros((1,b))
    params['b3'][0,-1] = -2.
    return params


def gradient(net,x,y,breach):
    """Smooth L1 for physical residuals and a weighted binary log loss."""
    f = np.tanh(x@net['W1']+net['b1'])
    h = np.tanh(f@net['W2']+net['b2'])
    p = h@net['W3']+net['b3']
    delta = np.clip(p[:,:-1]-y,-1.,1.)
    delta[:,:30] /= 30.
    delta[:,30:] /= 4.
    prob = 1./(1.+np.exp(-p[:,-1]))
    dp = np.column_stack((delta,.55*(prob-breach)*(1.+2.*breach)))/len(x)
    dh = (dp@net['W3'].T)*(1.-h*h)
    df = (dh@net['W2'].T)*(1.-f*f)
    return dict(W3=h.T@dp,b3=dp.sum(0,keepdims=True),W2=f.T@dh,b2=dh.sum(0,keepdims=True),
                W1=x.T@df,b1=df.sum(0,keepdims=True))


def fit_one(x,y,target,seed):
    rng = np.random.default_rng(seed+1)
    net = initialize(x.shape[1],seed)
    m = {k:np.zeros_like(w) for k,w in net.items()}
    v = {k:np.zeros_like(w) for k,w in net.items()}
    n = 0
    for epoch in range(ROUNDS):
        rate = .002*(1.-.85*epoch/ROUNDS)
        order = rng.permutation(len(x))
        for start in range(0,len(order),128):
            index = order[start:start+128]
            gradients = gradient(net,x[index],y[index],target[index])
            n += 1
            for k,g in gradients.items():
                if k.startswith('W'):
                    g += .00008*net[k]
                m[k] = .9*m[k]+.1*g
                v[k] = .999*v[k]+.001*g*g
                net[k] -= rate*(m[k]/(1.-.9**n))/(np.sqrt(v[k]/(1.-.999**n))+1.e-8)
    return net


def fit(data):
    take = data['subset']=='train'
    x = data['x'][take]
    y = data['y'][take]
    standard = dict(mean=x.mean(0),scale=np.maximum(x.std(0),.001))
    x = model.standardize(x,standard)
    label = (y[:,30:].max(1)>20.).astype(float)
    residual = (y-data['base'][take])/model.SCALE
    nets = [fit_one(x,residual,label,SEED+100*i) for i in range(model.ENSEMBLE)]
    return dict(standard,**{k:np.stack([q[k] for q in nets]) for k in nets[0]})


def scores(y,p):
    target = y[:,:30].reshape(-1,5,3,2)
    est = p[:,:30].reshape(-1,5,3,2)
    diff = model.norm(target-est)
    peaks = abs(p[:,30:]-y[:,30:])
    overall = abs(p[:,30:].max(1)-y[:,30:].max(1))
    failed = y[:,30:].max(1)>20.
    return dict(target_mm=dict(zip(TIMES,diff[:,:,0].mean(0).tolist())),
        neighbors_mm=dict(zip(TIMES,diff[:,:,1:].mean((0,2)).tolist())),
        phase_mae_mm=dict(zip(STAGES,peaks.mean(0).tolist())),
        peak_mae_mm=float(overall.mean()),peak_p95_mm=float(np.quantile(overall,.95)),
        breach_peak_mae_mm=float(overall[failed].mean()) if failed.any() else None)


def evaluate(data,net):
    y = data['y']
    p = model.decode(net,data['x'],data['base'])[0]
    result = {}
    for s in SPLITS:
        take = data['subset']==s
        branch = take & data['branch']
        result[s] = dict(layouts=int(len(np.unique(data['group'][take]))),
            strokes=int(take.sum()),branch_strokes=int(branch.sum()),
            breaches=int((data['event'][take]!='none').sum()),
            first_crossing=dict(Counter(data['event'][take].tolist())),
            model=scores(y[take],p[take]),guide=scores(y[take],data['base'][take]))
    return result


def verify(path,expected):
    with np.load(path,allow_pickle=False) as saved:
        if set(saved.files)!=set(expected):
            raise ValueError('Inconsistent saved keys')
        for k,v in expected.items():
            if v.dtype.kind=='f':
                np.testing.assert_allclose(v,saved[k],rtol=1.e-7,atol=1.e-7)
            else:
                np.testing.assert_array_equal(v,saved[k])


def run(publish=False):
    if publish and any(p.exists() for p in (TABLE,REPORT,model.MODEL)):
        raise FileExistsError('Use a clean destination for contact training')
    rows,files = records()
    data = dataset(rows)
    net = fit(data)
    report = dict(seed=SEED,epochs=ROUNDS,ensemble=model.ENSEMBLE,width=model.WIDTH,
                  inputs=files,metrics=evaluate(data,net))
    if publish:
        model.ROOT.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(TABLE,**data)
        np.savez_compressed(model.MODEL,**net)
    verify(TABLE,data)
    verify(model.MODEL,net)
    model.load()
    report.update(weights=digest(model.MODEL),table=digest(TABLE))
    if publish:
        save(REPORT,report)
    else:
        compare(report,read(REPORT),'V137 contact model')
    print(report['metrics'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
