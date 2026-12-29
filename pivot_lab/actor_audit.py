"""Replay V134's returned proposals and trace them to physical V136 strokes."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from reach_lab import contact
from unified_lab.arm_score import _scan
from . import actor, robot
from .score_protocol import generated


def review(plan, state, origin, goal, layout, net):
    h = plan['horizon']
    primary = h.get('rescue',{}).get('primary')
    trace = (primary or h)['actor134']
    if trace['disabled']:
        raise ValueError('Actor unexpectedly disabled')
    commands = generated(trace)
    out = dict(eligible=trace['eligible'],shifts=trace['shifts'],screened=trace['screened'],
               offers=[],fallback=None)
    if not commands:
        return out
    # The live estimator returns a float32 scalar. JSON round-trips it through Python float.
    mu = np.float32(plan['estimated_friction'])
    x = actor.context(state,origin,goal,mu,np.array(trace['parents']))
    pick,p,r = actor.choose(net,x,alternative=True)
    np.testing.assert_array_equal(actor.OFFSETS[pick],trace['left_mm'])
    np.testing.assert_allclose(p,trace['probabilities'],atol=1.e-8,rtol=0.)
    np.testing.assert_allclose(r,trace['distances'],atol=1.e-8,rtol=0.)
    if not contact.screen(contact.frame(state,layout),np.array(commands)).all():
        raise ValueError('Unscreened actor contact')
    d = None if primary else plan.get('descent128')
    pool = (primary or h)['finalists']
    if primary and any(q['feasible'] for q in pool):
        raise ValueError('Retry after a feasible primary')
    for j,cmd in enumerate(commands):
        matches = [i for i,q in enumerate(pool) if q['body']==0 and tuple(q['commands'][0])==cmd]
        feasible = [i for i in matches if pool[i]['feasible']]
        safe = [i for i in feasible if d and not d['rows'][i]['blocked']]
        proposed = bool(d and d['proposed'] in safe)
        issued = bool(d and d['selected'] in safe)
        if issued and (not plan['commands'] or tuple(plan['commands'][0])!=cmd):
            raise ValueError('Altered selected action')
        out['offers'].append(dict(command=list(cmd),base=trace['parents'][j],
            left_mm=trace['left_mm'][j],probabilities=trace['probabilities'][j],
            verified=bool(matches),feasible=bool(feasible),safe=bool(safe),
            proposed=proposed,issued=issued))
    if d and d['proposed'] is not None and any(r['proposed'] for r in out['offers']):
        # Restrict the *existing* finalist set to inherited queues. No replacement search.
        ids = [i for i,r in enumerate(d['rows']) if r and not r['blocked']
               and tuple(pool[i]['commands'][0]) not in commands]
        if ids:
            best = min(ids,key=lambda j:d['rows'][j]['total_m'])
            alt = pool[best]['commands'][0]
            chosen = pool[d['proposed']]['commands'][0]
            delta = np.subtract(chosen[:4],alt[:4]).reshape(2,2)
            out['fallback'] = dict(first=alt,change_mm=float(1000.*np.linalg.norm(delta,axis=1).max()),
                margin_mm=float(1000.*(d['rows'][best]['total_m']-d['rows'][d['proposed']]['total_m'])))
    return out


def trial(log,z,layout,net):
    plans = log['plans']
    xy = z['state'][:,:,:2].astype(float)
    miss = float(1000.*np.linalg.norm(xy[-1,0]-z['goal']))
    peak = float(1000.*np.linalg.norm(xy[:,1:]-xy[0,1:],axis=-1).max())
    if not np.array_equal(z['actions'],log['actions']):
        raise ValueError('Mismatch in physical action sequence')
    item = dict(split=log['split'],case=log['case'],success=miss<=10. and peak<=20.,
                miss_mm=miss,peak_mm=peak,third=None)
    if len(plans)>2 and 'horizon' in plans[2]:
        data = review(plans[2],z['observed'][2],z['observed'][0],z['goal'],layout,net)
        matches = [r for r in data['offers'] if r['issued']]
        if matches:
            if len(matches)!=1:
                raise ValueError('Duplicate credit')
            np.testing.assert_array_equal(matches[0]['command'],z['actions'][2])
        item['third'] = data
    return item


def summary(rows):
    third = [q['third'] for q in rows if q['third']]
    offers = [v for r in third for v in r['offers']]
    transitions = {k:sum(q[k] for q in offers) for k in
                   ('verified','feasible','safe','proposed','issued')}
    sent = [r for r in rows if r['third'] and any(v['issued'] for v in r['third']['offers'])]
    choices = Counter('left' if o['left_mm']>0 else 'right' for o in offers)
    return dict(third_searches=len(third),with_proposals=sum(bool(r['offers']) for r in third),
                eligible=sum(r['eligible'] for r in third),shifts=sum(r['shifts'] for r in third),
                screened=sum(r['screened'] for r in third),commands=len(offers),
                **transitions,by_direction=dict(choices),issued_success=sum(r['success'] for r in sent),
                issued_breach=sum(r['peak_mm']>20. for r in sent),
                issued_layouts=[[r['split'],r['case']] for r in sent])


def audit(root=robot.ROOT,publish=False):
    dest = root/'effects.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    model = digest(actor.MODEL)
    if model!=read(actor.ROOT/'training.json')['hashes']['weights']:
        raise ValueError('Different V134 weights')
    net = actor.load()
    inputs,rows = {},[]
    def track(file):
        inputs[file.relative_to(root).as_posix()] = digest(file)
        return file
    modes,spec,_ = robot.protocol('paired')
    for s in robot.FAMILIES:
        folder = root/'paired'/s
        meta = read(track(folder/'manifest.json'))
        seed,count = spec[s][:2]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or (meta['block'],meta['split'],meta['seed'])!=('paired',s,seed)
                or meta['actor_sha256']!=model or tuple(meta['modes'])!=modes
                or meta['recordings']!=[f'{m}-{i:03d}' for i in range(count) for m in modes]):
            raise ValueError('Wrong actor replay roster')
        layout = _scan(track(folder/'scan.npz'),meta['scan_sha256'])[2]
        for i in range(count):
            stem = folder/f'full-{i:03d}'
            log = read(track(stem.with_suffix('.json')))
            if (log['split'],log['case'],log['mode'])!=(s,i,'full') or not log['shared_probe']:
                raise ValueError('Wrong trial')
            with np.load(track(stem.with_suffix('.npz')),allow_pickle=False) as src:
                z = {k:src[k] for k in ('observed','goal','actions','state')}
            rows.append(trial(log,z,layout,net))
    result = dict(model=model,inputs=inputs,rows=rows,summary=summary(rows))
    if publish:
        save(dest,result)
    else:
        compare(result,read(dest),'V134 proposal effects')
    print(result['summary'])
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path,nargs='?',default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
