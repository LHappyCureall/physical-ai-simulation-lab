"""V138. Offline Monte Carlo policy improvement with a displacement constraint."""
from argparse import ArgumentParser
from collections import Counter
from itertools import groupby

import numpy as np
import torch
from torch import nn

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import contact_data as archive, safe

SEED = 138040
EPOCHS = 40
ROUNDS = (('finale','guard'),('descent','focus'),('pivot',))
DISCOUNT = .95


def make_data():
    """The same physical layout, policies and forks always share a split."""
    rows,files = archive.records()
    data = []
    for stem,items in groupby(rows,key=lambda t:t[-1]['source']):
        steps = list(items)
        path = archive.ARCHIVE/stem
        log = read(path.with_suffix('.json'))
        branch = steps[0][-1]['branch']
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as f:
            xy = f['state'][:,:,:2].astype(float)
            miss = float(1000.*np.linalg.norm(xy[-1,0]-f['goal']))
        prefix_peak = 0.
        origin = xy[0]
        if branch:
            earlier = archive.ARCHIVE/'focus/paired'/log['split']/f"full-{log['source']:03d}.npz"
            with np.load(earlier,allow_pickle=False) as src:
                prefix = src['state'][:int(src['ticks'][2])+1,:,:2].astype(float)
            origin = prefix[0]
            prefix_peak = 1000.*np.linalg.norm(prefix[:,1:]-origin[1:],axis=2).max()
        peak = max(prefix_peak,1000.*np.linalg.norm(xy[:,1:]-origin[1:],axis=2).max())
        violation = float(peak>20.)
        hit = float(miss<=10. and not violation)
        terminal = hit-.5*min(1.,miss/50.)
        for j,(args,_,_,info) in enumerate(steps):
            index = info['stroke']-1-(2 if branch else 0)
            p = log['plans'][index]
            lo = int(log['ticks'][index])
            # A past violation is irreversible. Do not assign its cost to a later action.
            if prefix_peak>20. or np.linalg.norm(xy[:lo+1,1:]-origin[1:],axis=2).max()>.020:
                continue
            left = len(steps)-j
            gain = DISCOUNT**(left-1)*terminal-.02*left
            x = safe.features(*args)[0]
            options = []
            seen = set()
            for i,c in enumerate(p['horizon']['finalists']):
                if not c['feasible']:
                    continue
                d = p.get('descent128')
                if d and (d['rows'][i] is None or d['rows'][i]['blocked']):
                    continue
                cmd = tuple(c['commands'][0])
                if cmd not in seen:
                    options.append(c)
                    seen.add(cmd)
            # Historical choices were logged before branch perturbations. The dual
            # uses unmodified historical menus only. Fit both critics on all executions.
            menu = safe.features(*args[:-1],options) if options and not branch else None
            data.append((x,gain,violation,menu,info))
    for group,entries in groupby(sorted(data,key=lambda t:t[-1]['group']),key=lambda t:t[-1]['group']):
        if len({t[-1]['subset'] for t in entries})!=1:
            raise ValueError('Layout split across training and validation')
    return data,files


def update_dual(net,menus,start):
    """Projected dual ascent over the fitted cost of each improved categorical policy."""
    n = len(menus)
    valid = np.arange(max(map(len,menus)))[None,:]<np.array(list(map(len,menus)))[:,None]
    g,c = np.zeros(valid.shape),np.zeros(valid.shape)
    g[valid],c[valid] = safe.values(net,np.vstack(menus))
    def stats(dual):
        pi = safe.improve(g,c,dual,valid)
        return dict(dual=float(dual),cost=float((pi*c).sum()/n),
                    reward=float((pi*g).sum()/n))
    dual = start
    for _ in range(80):
        v = stats(dual)
        dual = float(np.clip(dual+1.5*(v['cost']-safe.LIMIT),0.,safe.MAX_DUAL))
    return dict(menus=n,multiple=int(sum(valid.sum(1)>1)),prior=stats(0.),after=stats(dual),
                best_case_cost=float(np.where(valid,c,np.inf).min(1).mean()))


def metrics(net,examples,baseline):
    x,g,c = (np.asarray([item[j] for item in examples]) for j in range(3))
    gain,prob = safe.values(net,x)
    return dict(n=len(examples),layouts=len({t[-1]['group'] for t in examples}),
                executed_branches=sum(t[-1]['branch'] for t in examples),
                breaches=int(c.sum()),expected=float(prob.sum()),
                brier=float(np.mean((c-prob)**2)),constant_brier=float(np.mean((c-baseline[1])**2)),
                mse=float(np.mean((g-gain)**2)),constant_mse=float(np.mean((g-baseline[0])**2)))


def calibrate(net,cal):
    """Nonnegative logit shrinkage fitted outside the critic training partition."""
    x = np.stack([t[0] for t in cal])
    y = np.array([t[2] for t in cal])
    _,q = safe.values(net,x)
    z = np.log(np.maximum(q,1.e-8)/np.maximum(1.-q,1.e-8))
    # For each temperature find an intercept that matches the observed event count.
    grid = np.linspace(0.,1.,101)
    lo,hi = np.full(101,-25.),np.full(101,25.)
    for _ in range(45):
        b = (lo+hi)/2.
        prob = 1./(1.+np.exp(-b[:,None]-grid[:,None]*z))
        low = prob.mean(1)<y.mean()
        lo,hi = np.where(low,b,lo),np.where(low,hi,b)
    score = np.mean((prob-y)**2,axis=1)
    j = int(score.argmin())
    net.update(offset=np.array(b[j]),slope=np.array(grid[j]))
    return dict(n=len(y),raw_brier=float(np.mean((q-y)**2)),brier=float(score[j]),
                offset=float(b[j]),slope=float(grid[j]))


def fit(rows):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    train = [t for t in rows if t[-1]['subset']=='train']
    dev = [t for t in rows if t[-1]['subset']=='development']
    x = np.stack([t[0] for t in train])
    y = np.array([t[1:3] for t in train])
    levels = np.array([next(i for i,r in enumerate(ROUNDS) if t[-1]['source'].split('/')[0] in r)
                       for t in train])
    mean = x[levels==0].mean(0)
    scale = np.maximum(x[levels==0].std(0),1.e-5)
    inputs = torch.from_numpy(np.clip((x-mean)/scale,-4.,4.))
    targets = torch.from_numpy(y)
    policy = nn.Sequential(nn.Linear(x.shape[1],40),nn.Tanh(),nn.Linear(40,2)).double()
    optimizer = torch.optim.AdamW(policy.parameters(),lr=.006,weight_decay=.02)
    dual = 0.
    rounds = []
    for k,bases in enumerate(ROUNDS):
        take = levels<=k
        a,b = inputs[take],targets[take]
        for _ in range(EPOCHS):
            out = policy(a)
            loss = torch.mean((out[:,0]-b[:,0])**2)+nn.functional.binary_cross_entropy_with_logits(
                out[:,1],b[:,1])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(),2.)
            optimizer.step()
        net = dict(W1=policy[0].weight.detach().numpy().T.copy(),b1=policy[0].bias.detach().numpy().copy(),
                   W2=policy[2].weight.detach().numpy().T.copy(),b2=policy[2].bias.detach().numpy().copy(),
                   mean=mean,scale=scale,offset=np.array(0.),slope=np.array(1.))
        cal = [t for t in rows if t[-1]['subset']=='calibration' and
               t[-1]['source'].split('/')[0] in sum(ROUNDS[:k+1],())]
        raw = metrics(net,dev,y.mean(0)) if k+1==len(ROUNDS) else None
        calibration = calibrate(net,cal)
        menus = [t[3] for i,t in enumerate(train) if take[i] and t[3] is not None]
        step = update_dual(net,menus,dual)
        dual = step['after']['dual']
        net['dual'] = np.array(dual)
        rounds.append(dict(bases=list(bases),added=int(sum(levels==k)),replayed=int(sum(levels<k)),
                           train=metrics(net,[t for i,t in enumerate(train) if take[i]],y[take].mean(0)),
                           policy=step,calibration=calibration))
    check = metrics(net,dev,y.mean(0))
    # A prediction check only. Action improvement is assessed on fresh paired executions.
    retained = check['mse']<=check['constant_mse'] and check['brier']<=check['constant_brier']
    return net,dict(seed=SEED,discount=DISCOUNT,epochs_per_round=EPOCHS,budget=safe.LIMIT,
                    temperature=safe.TEMPERATURE,rounds=rounds,uncalibrated=raw,development=check,retained=retained,
                    counts=dict(Counter(t[-1]['subset'] for t in rows)))


def verify(publish=False):
    rows,files = make_data()
    net,receipt = fit(rows)
    path = safe.ROOT/'fit.json'
    if publish:
        if safe.MODEL.exists() or path.exists():
            raise FileExistsError('Use a clean output directory')
        safe.ROOT.mkdir(exist_ok=True,parents=True)
        np.savez(safe.MODEL,**net)
    for k,value in safe.load().items():
        np.testing.assert_allclose(value,net[k],rtol=0.,atol=1.e-9)
    receipt.update(inputs=files,weights=digest(safe.MODEL))
    if publish:
        save(path,receipt)
    else:
        compare(receipt,read(path),'V138 constrained critic')
    for r in receipt['rounds']:
        print(r['added'],r['replayed'],r['policy'])
    print('Retention',receipt['retained'],receipt['development'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    verify(**vars(cli.parse_args()))
