"""Fit the V152 policy from measured continuations after matching the entire probe tape."""
from argparse import ArgumentParser
import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from repeat_lab.score import checkpoint,outcome,load,physical
from repeat_lab.credit_fit import backup,decision
from unified_lab.arm_score import _scan
from . import returns,forks
from .forks import old

REPORT = returns.ROOT/'fit.json'


def sequence(z,log):
    stats = outcome(z['state'],z['goal'])
    features,prior,history = [],[],[]
    x = z['observed']
    for k,cmd in enumerate(z['actions']):
        if k:
            p = log['plans'][k]
            d = p['descent128']
            account = d['rows'][d['selected']]['rl']
            prior.append(account['gain']-account['dual']*account['prob'])
            features.append(decision(z,log,k,history,x[0]))
        history.append((x[k],cmd,x[k+1],log['hand_impulse_Ns'][k]))
    if not features:
        raise ValueError('No second push')
    g = backup(stats['final_mm'],stats['peak_mm'],prior)
    return dict(x=np.stack(features),q=np.array(prior),g=g,stats=stats)


def read_panel(root):
    pairs,files = [],{}
    for split in old.FAMILIES:
        folder = root/split
        header = read(folder/'manifest.json')
        ids = forks.schedule(split)
        if (header['ids']!=ids or len(ids)!=forks.N or header['split']!=split or
                (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()):
            raise ValueError('Incomplete intervention set')
        names = [f'full-{2*i+side:03d}' for i in range(len(ids))
                 for side in ([0,1] if i%2==0 else [1,0])]
        if header['recordings']!=names or header['hz']!=240:
            raise ValueError('Intervention order or clock changed')
        scan = _scan(folder/'scan.npz',header['scan_sha256'])
        layouts = old.protocol('paired')[2](split)
        for f in sorted(folder.iterdir()):
            if f.suffix in ('.npz','.json'):
                files[f.relative_to(root).as_posix()] = digest(f)
        for i,source in enumerate(ids):
            stem = old.ROOT/'paired'/split/f'full-{source:03d}'
            original = load(stem,(split,source,'full'))
            key = checkpoint(*original)
            branches,commands = [],[]
            for side in range(2):
                j = 2*i+side
                z,log = load(folder/f'full-{j:03d}',(split,j,'full'))
                physical(z,log,layouts[source],header,scan)
                if not np.array_equal(z['observed'][:2],original[0]['observed'][:2]):
                    raise ValueError('Different probe observations')
                if checkpoint(z,log)!=key:
                    raise ValueError('Probe history differs from source')
                p = log['plans'][1]
                control = p['experiment']
                choices = forks.options(p)
                if control!=dict(choices=choices,assigned=choices[side],source=source,side=side):
                    raise ValueError('Assignment changed')
                if len(z['actions'])<2 or p['descent128']['selected']!=choices[side]:
                    continue
                branches.append(sequence(z,log))
                commands.append(z['actions'][1])
            ok = len(commands)==2 and np.linalg.norm(commands[0][:4]-commands[1][:4])>=.002
            pairs.append(dict(split=split,slot=i,source=source,hash=key,holdout=i==forks.N-1,
                              eligible=bool(ok),branches=branches if ok else []))
    return pairs,files


def objective(w,x,g):
    """Entropy-regularized expected multi-step return over two observed actions per state."""
    score = x@w
    score -= score.max(axis=1,keepdims=True)
    probs = np.exp(score)
    probs /= probs.sum(axis=1,keepdims=True)
    utility = g-.18*np.log(2*probs)
    avg = (utility*probs).sum(axis=1,keepdims=True)
    gradient = (probs*(utility-avg))[:,:,None]*x
    return float(avg.mean()-.04*(w@w)),gradient.sum(axis=1).mean(0)-.08*w


def solve(pairs):
    train = [p['branches'] for p in pairs if p['eligible'] and not p['holdout']]
    if len(train)<8:
        raise ValueError('Insufficient exact pairs')
    a = np.stack([[r['x'][0] for r in pair] for pair in train])
    advantage = np.array([[r['g'][0] for r in pair] for pair in train])
    x = returns.design(a.reshape(-1,65)).reshape(len(train),2,-1)
    w = np.zeros(returns.D)
    for _ in range(300):
        _,gradient = objective(w,x,advantage)
        w += .18*gradient
    # Only relative values affect the shortlist. Pair-balanced ridge regression
    # keeps a long failed rollout from dominating shorter continuations.
    lhs,rhs = 12*np.eye(returns.D),np.zeros(returns.D)
    for pair in train:
        for b in pair:
            design = returns.design(b['x'])
            y = b['g']-b['q']
            lhs += design.T@design/len(y)
            rhs += design.T@y/len(y)
    return dict(actor=w,critic=np.linalg.solve(lhs,rhs))


def describe(pair,net):
    info = {k:v for k,v in pair.items() if k!='branches'}
    if not pair['eligible']:
        return info
    rows = pair['branches']
    x = np.stack([r['x'][0] for r in rows])
    y = returns.design(x)@net['actor']
    pick = int(np.argmax(y))
    return dict(**info,actor_pick=pick,alternatives=[
        dict(**r['stats'],steps=len(r['g']),return_value=float(r['g'][0]),score=float(s))
        for r,s in zip(rows,y)])


def main(publish=False):
    pairs,files = read_panel(forks.ROOT)
    net = solve(pairs)
    info = dict(files=files,rows=[describe(pair,net) for pair in pairs])
    for held in (False,True):
        subset = [r for r in info['rows'] if r['holdout']==held and r['eligible']]
        print('held out',held,len(subset),'passes for nominal, alternative, actor',
              [sum(r['alternatives'][i if i<2 else r['actor_pick']]['success'] for r in subset) for i in range(3)])
    if publish:
        returns.ROOT.mkdir(parents=True,exist_ok=True)
        if REPORT.exists() or returns.WEIGHTS.exists():
            raise FileExistsError(REPORT)
        np.savez_compressed(returns.WEIGHTS,**net)
        save(REPORT,dict(**info,weights=digest(returns.WEIGHTS)))
    else:
        for k,v in returns.load().items():
            np.testing.assert_allclose(v,net[k],rtol=0,atol=1.e-9)
        compare(dict(**info,weights=digest(returns.WEIGHTS)),read(REPORT),'V152 branches')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    main(**vars(cli.parse_args()))
