"""Independent V120 terminal forecasts, paired outcomes and fixed-pool repricing."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from budget_lab.train import GAMMA
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from tandem_lab.learn_data import load
from . import robot,value
from .value_train import metrics


def labels(z,j):
    """Rebuild the physical reward independently from the recorded states."""
    ticks = z['ticks']
    xy = z['state'][:,:,:2].astype(float)
    if (ticks[0]!=0 or ticks[-1]!=len(xy)-1 or len(ticks)!=len(z['actions'])+1 or
            not np.isfinite(xy).all() or (np.diff(ticks)<=0).any() or not 3<=j<len(ticks)-1<=5):
        raise ValueError('Invalid terminal stream')
    distance = np.linalg.norm(xy[ticks,0]-z['goal'],axis=1)*1000.
    drift = float(np.linalg.norm(xy[:,1:]-xy[0,1:],axis=-1).max()*1000.)
    excess = max(0.,float(distance[-1]-10.))
    success = bool(distance[-1]<=10. and drift<=20.)
    reward = 1. if success else -.30-min(.45,.008*excess)-.55*(drift>20.)
    for k in reversed(range(j,len(distance)-1)):
        if k!=len(distance)-2:
            reward *= GAMMA
        reward += .18*float(np.clip((distance[k]-distance[k+1])/60.,-1.,1.))-.035
    return {'success':success,'return':reward,'miss_mm':excess}


def action(f):
    return f['body'],tuple(f['commands'][0])


def reprice(pool,pick,preds):
    """Hold the visited queues, drift feasibility, tilt guard and angular fees fixed."""
    ids = [i for i,f in enumerate(pool) if f['feasible']]
    measured = np.array([f['cost_m'] for f in pool])
    if min(ids,key=measured.__getitem__)!=pick:
        raise ValueError('Wrong issued index')
    recorded = np.array([f['finish120']['return_m'] for f in pool])
    expected = np.array([[r['finish120'][k] for r in pool] for k in ('success','return_value','miss_mm')])
    fitted = preds['weights']
    np.testing.assert_allclose(expected,[fitted[k] for k in value.OUTPUTS],rtol=0.,atol=1.e-8)
    scores = {name:value.utility(p) for name,p in preds.items()}
    fees = {name:(-.006*s).clip(-.006,.006) for name,s in scores.items()}
    np.testing.assert_allclose(recorded,fees['weights'],rtol=0.,atol=1.e-10)
    revised = measured-recorded+fees['control']
    control = min(ids,key=revised.__getitem__)
    off = min(ids,key=(measured-recorded).__getitem__)
    best = {name:max(ids,key=pred.__getitem__) for name,pred in scores.items()}
    return dict(feasible=len(ids),actions=len({action(pool[i]) for i in ids}),
                selected=pick,control=control,without=off,changed_queue=control!=pick,
                changed_action=action(pool[control])!=action(pool[pick]),
                changed_without=action(pool[off])!=action(pool[pick]),
                changed_utility=action(pool[best['weights']])!=action(pool[best['control']]),
                avg_abs_fee_change_mm=float(np.mean(abs(fees['control'][ids]-recorded[ids]))*1000.))


def trial(models,mode,log,z):
    rows = {}
    for j in range(3,len(z['actions'])):
        plan = log['plans'][j]
        h = plan['horizon']
        pool,pick = h['finalists'],h['selected']
        if not pool[pick]['feasible']:
            raise ValueError('Invalid selected command')
        cmd = np.array([f['commands'][0] for f in pool])
        after = np.array([f['path'][0] for f in pool])
        np.testing.assert_allclose(z['actions'][j],cmd[pick],atol=1.e-8,rtol=0.)
        args = z['observed'][j],z['observed'][0],z['goal'],5-j,plan['estimated_friction'],cmd,after
        preds = {name:value.predict(model,*args) for name,model in models.items()}
        ranking = reprice(pool,pick,preds) if mode=='full' else None
        rows[j+1] = dict(action=cmd[pick].tolist(),depth=len(pool[pick]['commands']),
                         actual=labels(z,j),ranking=ranking,**{
                         name:{k:float(a[pick]) for k,a in pred.items()} for name,pred in preds.items()})
    return rows


def calibration(rows,name):
    p,y = [np.array([[r[k][f] for f in value.OUTPUTS] for r in rows]) for k in (name,'actual')]
    out = metrics(p,y)
    bins = np.minimum(4,(p[:,0]*5.).astype(int))
    out['bins'] = [dict(index=i,n=int(mask.sum()),predicted=float(p[mask,0].mean()),
                        observed=float(y[mask,0].mean())) for i in range(5) if (mask:=bins==i).any()]
    return out


def summary(rows):
    if not rows:
        return None
    rank = [r['ranking'] for r in rows if r['ranking'] is not None]
    ranking = None
    if rank:
        ranking = {k:sum(r[k] for r in rank) for k in
                   ('changed_action','changed_queue','changed_without','changed_utility')}
        ranking.update(multiple=sum(r['actions']>1 for r in rank),
                       avg_abs_fee_change_mm=float(np.mean([r['avg_abs_fee_change_mm'] for r in rank])))
    return dict(n=len(rows),weights=calibration(rows,'weights'),control=calibration(rows,'control'),
                ranking=ranking)


def contrast(row,states):
    a,b = states
    translation = float(np.linalg.norm(a[:,:3]-b[:,:3],axis=1).max()*1000.)
    q,r = a[:,3:7],b[:,3:7]
    dot = abs((q*r).sum(1))/(np.linalg.norm(q,axis=1)*np.linalg.norm(r,axis=1))
    angle = float(np.degrees(2*np.arccos(dot.clip(0.,1.))).max())
    old,new = row['v116'],row['full']
    delta = float(np.max(abs(np.asarray(old['action'])[:4]-new['action'][:4]))*1000.)
    gain = new['actual']['return']-old['actual']['return']
    return dict(translation_mm=translation,rotation_deg=angle,change_mm=delta,
                matched=translation<=2. and angle<=5.,distinct=delta>=2.,gain=gain,
                utility_gain={k:float(value.utility(new[k])-value.utility(old[k])) for k in ('weights','control')})


def paired(rows):
    joint = [r['contrast'] for r in rows if r['contrast'] is not None]
    close = [r for r in joint if r['matched']]
    changed = [r for r in close if r['distinct']]
    eligible = [r for r in changed if abs(r['gain'])>.10]
    return dict(both=len(joint),matched=len(close),distinct=len(changed),separated=len(eligible),
                correct={k:sum(r['gain']*r['utility_gain'][k]>0 for r in eligible)
                         for k in ('weights','control')})


def audit(root=robot.ROOT,publish=False):
    path = root/'value.json'
    if publish and path.exists():
        raise FileExistsError(path)
    training = read(value.DEST/'training.json')
    models,files,rows = {},{},[]
    for key in ('weights','control'):
        p = value.DEST/f'{key}.npz'
        if digest(p)!=training['hashes'][key]:
            raise ValueError('Changed checkpoint')
        models[key] = value.load(p)
    modes,splits,_ = robot.protocol('paired')
    if tuple(modes)!=('v116','full'):
        raise ValueError('Wrong paired protocol')
    for s in robot.FAMILIES:
        folder = root/'paired'/s
        meta = read(folder/'manifest.json')
        files[(folder/'manifest.json').relative_to(root.parent).as_posix()] = digest(folder/'manifest.json')
        roster = [f'{mode}-{i:03d}' for i in range(27) for mode in modes]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or meta['seed']!=splits[s][0] or meta['block']!='paired' or meta['recordings']!=roster
                or meta['value_sha256']!=training['hashes']['weights']):
            raise ValueError('Incomplete terminal panel or wrong checkpoint')
        for i in range(27):
            arms,states = {},{}
            for mode in modes:
                log,z = load(folder/f'{mode}-{i:03d}',files,root)
                if (log['split'],log['case'],log['mode'])!=(s,i,mode):
                    raise ValueError('Wrong test recording')
                arms[mode] = trial(models,mode,log,z)
                states[mode] = z['state'][z['ticks']].astype(float)
                if mode=='v116':
                    goal = z['goal']
                else:
                    np.testing.assert_array_equal(goal,z['goal'])
                    np.testing.assert_allclose(states[mode][0,:,:2],states['v116'][0,:,:2],atol=.0001,rtol=0.)
            for j in (4,5):
                if any(j in arm for arm in arms.values()):
                    row = dict(split=s,case=i,push=j,contrast=None,**{m:arms[m].get(j) for m in modes})
                    if all(row[m] for m in modes):
                        row['contrast'] = contrast(row,[states[m][j-1] for m in modes])
                    rows.append(row)
    spans = [('all',0),('fourth',4),('fifth',5)]
    stats = {m:{k:summary([r[m] for r in rows if r[m] and j in (0,r['push'])]) for k,j in spans}
             for m in modes}
    stats['paired'] = {k:paired([r for r in rows if j in (0,r['push'])]) for k,j in spans}
    report = dict(hashes=training['hashes'],inputs=files,summary=stats,cases=rows)
    if publish:
        save(path,report)
    else:
        compare(report,read(path),'Independent terminal forecasts')
    print(stats['full']['all']['ranking'],stats['paired'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=lambda p:Path(p).resolve(),nargs='?',default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
