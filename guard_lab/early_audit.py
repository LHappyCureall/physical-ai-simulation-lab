"""V124. Reconstruct early contact labels, uncertainty and feasible-pool action differences."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from budget_lab.train import GAMMA
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from tandem_lab.learn_data import load
from . import early,robot
from .early_train import metrics


def labels(z,j):
    """Independent first-stroke and terminal outcomes on the recorded execution."""
    ticks = z['ticks']
    xy = z['state'][:,:,:2].astype(float)
    if (j not in (1,2) or not j<len(ticks)-1<=5 or len(z['actions'])+1!=len(ticks)
            or ticks[0]!=0 or ticks[-1]!=len(xy)-1 or (np.diff(ticks)<=0).any()
            or not np.isfinite(xy).all()):
        raise ValueError('Bad early action stream')
    error = np.linalg.norm(xy[ticks,0]-z['goal'],axis=1)*1000.
    drift = np.linalg.norm(xy[:,1:]-xy[0,1:],axis=-1).max(1)*1000.
    peak = float(drift[ticks[j]:ticks[j+1]+1].max())
    success = bool(error[-1]<=10. and drift.max()<=20.)
    reward = 1. if success else -.30-min(.45,.008*max(0.,error[-1]-10.))-.55*(drift.max()>20.)
    for k in reversed(range(j,len(error)-1)):
        if k<len(error)-2:
            reward *= GAMMA
        reward += .18*float(np.clip((error[k]-error[k+1])/60.,-1.,1.))-.035
    return dict(breach=float(peak>20.),peak_mm=peak,return_value=float(reward),success=success)


def action(f):
    return f['body'],tuple(f['commands'][0])


def rank(pool,pick,pred):
    """Only change the V121–122 fee, retaining the actual downstream exposures."""
    valid = [i for i,f in enumerate(pool) if f['feasible']]
    cost = np.array([f['cost_m'] for f in pool])
    if not valid or min(valid,key=cost.__getitem__)!=pick:
        raise ValueError('Different final selection')
    saved = {k:np.array([f['early124'][k] for f in pool]) for k in (*early.OUTPUTS,'fee_m')}
    for key in early.OUTPUTS:
        np.testing.assert_allclose(pred['full'][key],saved[key],rtol=0.,atol=1.e-8)
    fee = early.cost(pred['full'])
    np.testing.assert_allclose(fee,saved['fee_m'],rtol=0.,atol=1.e-10)
    regression = early.cost(pred['control'])
    no_fee = min(valid,key=(cost-saved['fee_m']).__getitem__)
    no_pair = min(valid,key=(cost-saved['fee_m']+regression).__getitem__)
    return dict(feasible=len(valid),actions=len({action(pool[i]) for i in valid}),selected=pick,
                without=no_fee,control=no_pair,changed_queue=pick!=no_pair,
                changed_action=action(pool[pick])!=action(pool[no_pair]),
                changed_without=action(pool[pick])!=action(pool[no_fee]),
                mean_fee_shift_mm=float(np.mean(abs(regression[valid]-fee[valid]))*1000.))


def trial(log,z,models):
    out = {}
    for j in range(1,min(3,len(z['actions']))):
        plan = log['plans'][j]
        h = plan['horizon']
        pick,pool = h['selected'],h['finalists']
        chosen = pool[pick]
        if not chosen['feasible']:
            raise ValueError('Unsafe command')
        np.testing.assert_allclose(z['actions'][j],chosen['commands'][0],rtol=0.,atol=1.e-8)
        states = z['observed'][j],z['observed'][0],z['goal'],5-j,plan['estimated_friction']
        pred = {k:early.predict(v,pool,*states) for k,v in models.items()}
        costs = {k:float(early.cost(p)[pick]) for k,p in pred.items()}
        forecast = {key:float(a[pick]) for key,a in pred['full'].items()}
        out[j+1] = dict(action=chosen['commands'][0],body=chosen['body'],actual=labels(z,j),
            forecast=forecast,fee_m=costs,raw_mm=max(lane[0] for lane in chosen['raw_peaks_mm']),
            ranking=rank(pool,pick,pred) if log['mode']=='full' else None)
    return out


def summary(rows):
    if not rows:
        return None
    truth = np.array([[r['actual'][k] for k in early.OUTPUTS[:3]] for r in rows])
    pred = {k:np.array([r['forecast'][k] for r in rows]) for k in early.OUTPUTS}
    out = metrics(pred,truth)
    out['raw_mae_mm'] = float(np.mean(abs(np.array([r['raw_mm'] for r in rows])-truth[:,1])))
    out['bins'] = []
    p = pred['breach']
    for a,b in zip((0.,.05,.10,.20,.40),(.05,.10,.20,.40,1.01)):
        mask = (p>=a)&(p<b)
        if mask.any():
            out['bins'].append(dict(lower=a,n=int(mask.sum()),observed=float(truth[mask,0].mean()),
                                    predicted=float(p[mask].mean())))
    ranks = [r['ranking'] for r in rows if r['ranking'] is not None]
    if ranks:
        out['ranking'] = dict(multiple=sum(a['actions']>1 for a in ranks),
            mean_fee_shift_mm=float(np.mean([a['mean_fee_shift_mm'] for a in ranks])),
            **{k:sum(a[k] for a in ranks) for k in ('changed_queue','changed_action','changed_without')})
    return out


def contrast(row,states):
    a,b = states
    translation = float(np.linalg.norm(a[:,:3]-b[:,:3],axis=1).max()*1000.)
    q,r = a[:,3:7],b[:,3:7]
    dot = abs((q*r).sum(1))/(np.linalg.norm(q,axis=1)*np.linalg.norm(r,axis=1))
    rotation = float(np.degrees(2*np.arccos(dot.clip(0.,1.))).max())
    before,after = row['v120'],row['full']
    distance = float(np.max(abs(np.subtract(after['action'][:4],before['action'][:4])))*1000.)
    gain = after['actual']['return_value']-before['actual']['return_value']
    return dict(translation_mm=translation,rotation_deg=rotation,command_mm=distance,gain=gain,
                matched=translation<=2. and rotation<=5.,distinct=distance>=4.,
                preference={k:before['fee_m'][k]-after['fee_m'][k] for k in ('full','control')})


def order(rows):
    joint = [r['contrast'] for r in rows if r['contrast'] is not None]
    close = [q for q in joint if q['matched']]
    different = [q for q in close if q['distinct']]
    separated = [q for q in different if abs(q['gain'])>.10]
    return dict(both=len(joint),matched=len(close),distinct=len(different),separated=len(separated),
        correct={k:sum(q['preference'][k]*q['gain']>0. for q in separated) for k in ('control','full')})


def audit(root=robot.ROOT,publish=False):
    dest = root/'early.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    hashes = read(early.DEST/'training.json')['hashes']
    if (digest(early.MODEL)!=hashes['weights'] or digest(early.CONTROL)!=hashes['control']):
        raise ValueError('Different weights from training')
    models = early.load()
    modes,splits,_ = robot.protocol('paired')
    if tuple(modes)!=('v120','full'):
        raise ValueError('Unexpected comparison')
    rows,files = [],{}
    for s in robot.FAMILIES:
        folder = root/'paired'/s
        meta = read(folder/'manifest.json')
        files[(folder/'manifest.json').relative_to(root.parent).as_posix()] = digest(folder/'manifest.json')
        roster = [f'{m}-{i:03d}' for i in range(27) for m in modes]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or meta['block']!='paired' or meta['seed']!=splits[s][0] or meta['recordings']!=roster
                or meta['early_sha256']!=hashes['weights'] or meta['regress_sha256']!=hashes['control']):
            raise ValueError('Wrong panel or checkpoint')
        for i in range(27):
            arms,states = {},{}
            for m in modes:
                log,z = load(folder/f'{m}-{i:03d}',files,root)
                if (log['split'],log['case'],log['mode'])!=(s,i,m):
                    raise ValueError('Mislabeled trial')
                arms[m] = trial(log,z,models)
                states[m] = z['state'][z['ticks']].astype(float)
                if m=='v120':
                    goal = z['goal']
                else:
                    np.testing.assert_array_equal(z['goal'],goal)
                    np.testing.assert_allclose(states[m][0,:,:2],states['v120'][0,:,:2],rtol=0.,atol=.0001)
            for k in (2,3):
                if any(k in a for a in arms.values()):
                    row = dict(split=s,case=i,push=k,contrast=None,**{m:arms[m].get(k) for m in modes})
                    if all(row[m] for m in modes):
                        row['contrast'] = contrast(row,[states[m][k-1] for m in modes])
                    rows.append(row)
    spans = [('all',0),('second',2),('third',3)]
    stats = {m:{k:summary([r[m] for r in rows if r[m] and j in (0,r['push'])]) for k,j in spans}
             for m in modes}
    stats['paired'] = {k:order([r for r in rows if j in (0,r['push'])]) for k,j in spans}
    result = dict(inputs=files,summary=stats,cases=rows,hashes=hashes)
    if publish:
        save(dest,result)
    else:
        compare(result,read(dest),'V124 independent early decisions')
    print(stats['full']['all'],stats['paired'])
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=lambda p:Path(p).resolve(),nargs='?',default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
