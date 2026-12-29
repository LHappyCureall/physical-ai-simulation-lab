"""Reconstruct bounded actor and critic effects before any V128 visual veto."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from guard_lab import early
from guard_lab.score_protocol import fee
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import learn,robot


def same_action(a,b):
    return a['body']==b['body'] and a['commands'][0]==b['commands'][0]


def review(plan,baseline,updated,critic):
    """Remove only the new policy term, keeping the reviewed candidate list fixed."""
    h,d = plan['horizon'],plan['descent128']
    pool = h['finalists']
    ids = [i for i,x in enumerate(pool) if x['feasible']]
    if ([i for i,r in enumerate(d['rows']) if r is not None]!=ids
            or len(d['rows'])!=len(pool) or not ids):
        raise ValueError('Incorrect feasible mask')
    shifts,live,prior,base,regression = [],{},{},{},{}
    def correction(a,b):
        lim = learn.LIMIT_MM*.001
        return max(-lim,min(lim,fee(b)-fee(a)))
    for j,i in enumerate(ids):
        f,r = pool[i],d['rows'][i]
        a,b,c = ({k:float(p[k][j]) for k in early.OUTPUTS} for p in (baseline,updated,critic))
        for key,p in [('early124',a),('learn128',b)]:
            np.testing.assert_allclose([f[key][k] for k in p],list(p.values()),rtol=0.,atol=1.e-8)
        shift = correction(a,b)
        np.testing.assert_allclose([fee(a),shift],[f['early124']['fee_m'],f['learn128']['fee_m']],
                                   atol=1.e-10,rtol=0.)
        shifts.append(1000.*shift)
        prior[i] = h['tandem']['rows'][i]['total_m']
        price = prior[i]+shift+r['fee_m']
        np.testing.assert_allclose([price,price],[f['cost_m'],r['total_m']],atol=1.e-10,rtol=0.)
        if not r['blocked']:
            live[i] = r['total_m']
            base[i] = prior[i]+r['fee_m']
            regression[i] = prior[i]+correction(a,c)+r['fee_m']
    pick = min(live,key=live.get,default=None)
    if pick!=d['proposed'] or min(prior,key=prior.get)!=d['prior']:
        raise ValueError('Wrong approach comparison')
    def variant(cost):
        j = min(cost,key=cost.get,default=None)
        diff = bool(pick is not None and not same_action(pool[j],pool[pick]))
        return dict(index=j,command=diff,queue=pick!=j)
    return dict(proposed=pick,issued=d['selected'],verified=len(ids),allowed=len(live),
                without=variant(base),without_actor=variant(regression),shift_mm=shifts)


def trial(log,z,nets):
    for j,plan in enumerate(log['plans'][1:3],1):
        if 'descent128' not in plan:
            continue
        pool = plan['horizon']['finalists']
        verified = [f for f in pool if f['feasible']]
        x = early.features(verified,z['observed'][j],z['observed'][0],z['goal'],
                           5-j,plan['estimated_friction'])
        result = review(plan,*(early.forward(net,x) for net in nets))
        i = result['issued']
        if i is not None:
            np.testing.assert_allclose(z['actions'][j],pool[i]['commands'][0],atol=1.e-8,rtol=0.)
            r = z['state']
            lo,hi = z['ticks'][j:j+2]
            xy = r[lo:hi+1,1:,:2].astype(float)
            peak = float(1000.*np.linalg.norm(xy-r[0,1:,:2],axis=-1).max())
            result.update(peak_mm=peak,before=pool[i]['early124'],after=pool[i]['learn128'])
        elif j<len(z['actions']):
            raise ValueError('Unrecorded early contact')
        yield dict(split=log['split'],case=log['case'],push=j+1,**result)


def summarize(rows):
    if not rows:
        return None
    issued = [r for r in rows if r['issued'] is not None]
    shifts = np.array([s for r in rows for s in r['shift_mm']])
    result = dict(reviewed=len(rows),verified=len(shifts),issued=len(issued),
                  mean_abs_mm=float(np.mean(abs(shifts))),max_abs_mm=float(np.max(abs(shifts))),
                  at_bound=int(np.sum(abs(shifts)>=learn.LIMIT_MM-1.e-8)),
                  proposed=sum(r['proposed'] is not None for r in rows),
                  replacements=sum(r['proposed']!=r['issued'] for r in issued))
    for key in ('without','without_actor'):
        changes = [r for r in rows if r[key]['command']]
        result[key] = dict(changed_queue=sum(r[key]['queue'] for r in rows),
                           changed_command=len(changes),
                           layouts=len({(r['split'],r['case']) for r in changes}),
                           issued_as_proposed=sum(r['proposed']==r['issued'] for r in changes))
    if issued:
        y = np.array([r['peak_mm'] for r in issued])
        result['breaches'] = int((y>20.).sum())
        for key in ('before','after'):
            risk = np.array([r[key]['breach'] for r in issued])
            peak = np.array([r[key]['peak_mm'] for r in issued])
            result[key] = dict(brier=float(np.mean((risk-(y>20.))**2)),
                               peak_mae_mm=float(np.mean(abs(peak-y))))
    return result


def audit(root=robot.ROOT,publish=False):
    dest = root/'learned.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    hashes = read(learn.DEST/'training.json')['hashes']
    if digest(learn.MODEL)!=hashes['weights'] or digest(early.MODEL)!=hashes['parent']:
        raise ValueError('Changed policy')
    parent = early.load()['full']
    net = learn.load()
    nets = parent,net,dict(net,actor=parent['actor'])
    inputs,rows = {},[]
    modes,spec,_ = robot.protocol('paired')
    for s in robot.FAMILIES:
        folder = root/'paired'/s
        meta = read(folder/'manifest.json')
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or meta['seed']!=spec[s][0] or meta['learned_sha256']!=hashes['weights']
                or meta['early_sha256']!=hashes['parent'] or meta['recordings']!=[
                    f'{m}-{i:03d}' for i in range(27) for m in modes]):
            raise ValueError('Incomplete paired collection')
        for i in range(27):
            stem = folder/f'full-{i:03d}'
            for suffix in ('.json','.npz'):
                f = stem.with_suffix(suffix)
                inputs[f.relative_to(root).as_posix()] = digest(f)
            log = read(stem.with_suffix('.json'))
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
                z = {k:data[k] for k in ('observed','goal','actions','ticks','state')}
            if (log['split'],log['case'],log['mode'])!=(s,i,'full'):
                raise ValueError('Wrong trial')
            rows.extend(trial(log,z,nets))
    result = dict(inputs=inputs,hashes=hashes,rows=rows,summary=summarize(rows),
                  by_push={str(j):summarize([r for r in rows if r['push']==j]) for j in (2,3)})
    if publish:
        save(dest,result)
    else:
        compare(result,read(dest),'V128 learning effects')
    print(result['summary'])
    return result


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=lambda p:Path(p).resolve(),nargs='?',default=robot.ROOT)
    parser.add_argument('--publish',action='store_true')
    audit(**vars(parser.parse_args()))
