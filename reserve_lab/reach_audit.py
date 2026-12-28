"""Reconcile paired V116 search logs, issued actions and physical budget outcomes."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from tandem_lab.learn_data import load
from . import reach,robot
from .reach_train import measures


def admissions(h,forecast,command):
    """Review unique primary contacts separately from repeated queue prefixes."""
    rec = h['reserve']
    vector = h['vector']
    primary = h['rescue']['primary'] if 'rescue' in h else h
    if 'rescue' in h and any(f['feasible'] for f in primary['finalists']):
        raise ValueError('Recovery overlaps a valid primary queue')
    active = forecast['urgency']>=.40 or forecast['shortfall_mm']>=6.
    if rec['active']!=active:
        raise ValueError('Wrong remaining-budget trigger')
    np.testing.assert_allclose([rec['reach'][k] for k in reach.OUTPUTS],
                               [forecast[k] for k in reach.OUTPUTS],atol=1.e-8,rtol=0.)
    proposals = list(map(tuple,rec['candidates']))
    offset = vector['candidates']-len(proposals)
    ids = vector['indices']
    if (len(set(proposals))!=rec['offered'] or len(proposals)!=rec['offered'] or
            offset<0 or len(set(ids))!=len(ids) or len(ids)!=vector['retained'] or
            any(i<0 or i>=vector['candidates'] for i in ids) or (not active and proposals)):
        raise ValueError('Wrong candidate roster')
    kept = {proposals[i-offset] for i in ids if i>=offset}
    reviewed,feasible,queues,accepted = set(),set(),0,0
    for row in primary['finalists']:
        cmd = tuple(row['commands'][0])
        tagged = not row['body'] and cmd in kept
        if row['early']!=tagged:
            raise ValueError('Wrong early contact tag')
        if tagged:
            reviewed.add(cmd)
            queues += 1
            if row['feasible']:
                feasible.add(cmd)
                accepted += 1
    issued = False
    if command is not None:
        selected = h['finalists'][h['selected']]
        issued = bool(selected['early'])
        if issued and ('rescue' in h or tuple(selected['commands'][0]) not in feasible):
            raise ValueError('Early selection does not match an eligible queue')
    if len(kept)!=rec['kept'] or issued!=rec['selected']:
        raise ValueError('Wrong retained or dispatched count')
    return dict(active=active,proposed=len(proposals),kept=len(kept),reviewed=queues,
                reviewed_unique=len(reviewed),feasible=accepted,feasible_unique=len(feasible),issued=issued)


def trial(net,split,i,mode,log,z):
    if (log['split'],log['case'],log['mode'])!=(split,i,mode):
        raise ValueError('Wrong V116 identity')
    n = len(z['actions'])
    ticks = z['ticks']
    xy = z['state'][:,:,:2].astype(float)
    if (len(ticks)!=n+1 or ticks[0]!=0 or np.any(np.diff(ticks)<=0) or ticks[-1]!=len(xy)-1
            or not np.isfinite(xy).all() or not np.isfinite(z['goal']).all()
            or len(z['observed'])!=n+1 or len(log['plans']) not in (n,n+1)):
        raise ValueError('Incomplete V116 trajectory')
    drift = np.linalg.norm(xy[:,1:]-xy[0,1:],axis=-1).max(axis=1)
    miss = np.linalg.norm(xy[ticks,0]-z['goal'],axis=-1)
    success = bool(miss[-1]<=.010 and drift.max()<=.020)
    rows = {}
    for j in range(2,min(4,len(log['plans']))):
        plan = log['plans'][j]
        if plan.get('estimated_friction') is None:
            if n>j:
                raise ValueError('Missing pre-search friction')
            continue
        # Restore the scalar dtype used by the online material estimator.
        args = net,z['observed'][j],z['observed'][0],z['goal'],5-j,np.float32(plan['estimated_friction'])
        forecast = reach.predict(*args)
        h = plan.get('horizon',{})
        # The base planner can report a material estimate yet stop before a
        # nonempty contact set. Keep the decision and never invent queue evidence.
        if not h and (n>j or plan['commands'] or plan.get('reason')!='no admissible contact'):
            raise ValueError('Incomplete contact evidence')
        action,conditional = None,None
        if n>j:
            action = z['actions'][j].tolist()
            selected = h['finalists'][h['selected']]
            if not selected['feasible']:
                raise ValueError('Infeasible command dispatched')
            np.testing.assert_allclose(action,selected['commands'][0],atol=1.e-8,rtol=0.)
            conditional = reach.score(*args,np.array(selected['path'][:1]))[1][0]
            conditional = dict(zip(reach.OUTPUTS,conditional.tolist(),strict=True))
        early = admissions(h,forecast,action) if mode=='full' and h else None
        end = min(j+1,n)
        quota = max(0.,float(miss[j]*1000.-10.))/(5-j)
        progress = float((miss[j]-miss[end])*1000.)
        breach = bool(drift[:ticks[end]+1].max()>.020)
        observed = dict(success=success,shortfall_mm=max(0.,float(miss[-1]*1000.-10.)),
                        progress_mm=progress,urgency=breach or progress<quota)
        rows[j+1] = dict(centers=z['observed'][j,:,:2].tolist(),action=action,early=early,
                        status=log['status'],empty_pool=not h,
                        next_pose_complete=bool(np.isfinite(z['observed'][end]).all()),
                        search=forecast,command=conditional,observed=observed,quota_mm=quota,
                        quota_shortfall_mm=max(0.,quota-progress),breach=breach,retry='rescue' in h)
    return rows


def calibration(rows,view):
    rows = [r for r in rows if r[view] is not None]
    if not rows:
        return None
    pred,truth = (np.array([[row[k][f] for f in reach.OUTPUTS] for row in rows],float)
                  for k in (view,'observed'))
    out = measures(pred,truth)
    for key,j in [('success',0),('urgency',3)]:
        bins = np.minimum(4,(pred[:,j]*5.).astype(int))
        out[key+'_bins'] = [dict(index=i,n=int(mask.sum()),predicted=float(pred[mask,j].mean()),
                                  actual=float(truth[mask,j].mean()))
                             for i in range(5) if (mask:=bins==i).any()]
    return out


def summary(rows):
    if not rows:
        return None
    early = [r for r in rows if r['early'] is not None]
    counts = {k:sum(r['early'][k] for r in early) for k in early[0]['early']} if early else None
    funnel = None
    if early:
        active = [r['early'] for r in early if r['early']['active']]
        funnel = dict(triggered=len(active))
        for key in ('proposed','kept','reviewed','feasible','issued'):
            funnel[key] = sum(bool(r[key]) for r in active)
        dispatched = [r for r in early if r['early']['issued']]
        counts.update(hit_quota=sum(not r['quota_shortfall_mm'] for r in dispatched),
                      joint=sum(r['observed']['success'] for r in dispatched))
    return dict(searches=len(rows),issued=sum(r['action'] is not None for r in rows),
                empty_pool=sum(r.get('empty_pool',False) for r in rows),
                retries=sum(r['retry'] for r in rows),below_quota=sum(r['quota_shortfall_mm']>0 for r in rows),
                quota_mm=float(np.mean([r['quota_mm'] for r in rows])),
                quota_shortfall_mm=float(np.mean([r['quota_shortfall_mm'] for r in rows])),
                progress_mm=float(np.mean([r['observed']['progress_mm'] for r in rows])),
                early=counts,funnel=funnel,search=calibration(rows,'search'),command=calibration(rows,'command'))


def stages(rows,mode):
    return {k:summary([r[mode] for r in rows if r[mode] and (not j or r['push']==j)])
            for k,j in [('all',0),('third',3),('fourth',4)]}


def contrast(row):
    a,b = row['v112'],row['full']
    diff = np.asarray(a['centers'])-b['centers']
    delta_mm = float(np.linalg.norm(diff,axis=1).max()*1000.)
    u,v = a['action'],b['action']
    if u is None or v is None:
        changed = u!=v
    else:
        du = np.asarray(v)-u
        changed = bool(max(np.linalg.norm(du[:2]),np.linalg.norm(du[2:4]))>.002 or abs(du[4])>.020)
    return dict(split=row['split'],case=row['case'],push=row['push'],max_center_delta_mm=delta_mm,
                changed=changed,early=bool(b['early'] and b['early']['issued']),v112=a['observed']['success'],
                full=b['observed']['success'],progress_gain_mm=b['observed']['progress_mm']-
                a['observed']['progress_mm'],quota_shortfall_change_mm=b['quota_shortfall_mm']-
                a['quota_shortfall_mm'])


def paired(rows):
    matches = [contrast(r) for r in rows if r['v112'] and r['full']]
    changes = sorted([r for r in matches if r['changed']],key=lambda r:r['max_center_delta_mm'])
    return dict(matched=len(matches),changed=len(changes),changed_early=sum(r['early'] for r in changes),
                nearest=changes[:5],nearest_early=[r for r in changes if r['early']][:5],
                nearest_gain=[r for r in changes if r['full'] and not r['v112']][:3],
                nearest_loss=[r for r in changes if r['v112'] and not r['full']][:3])


def audit(root=robot.ROOT,publish=False):
    path = root/'reach.json'
    if publish and path.exists():
        raise FileExistsError(path)
    model = digest(reach.MODEL)
    if model!=read(reach.DEST/'training.json')['hashes']['weights']:
        raise ValueError('Wrong checkpoint')
    net = reach.load()
    modes,splits,_ = robot.protocol('paired')
    if tuple(modes)!=('v112','full'):
        raise ValueError('Changed comparisons')
    files,rows,terminal_gaps = {},[],[]
    for split in robot.FAMILIES:
        folder = root/'paired'/split
        manifest = read(folder/'manifest.json')
        files[(folder/'manifest.json').relative_to(root.parent).as_posix()] = digest(folder/'manifest.json')
        names = [f'{m}-{i:03d}' for i in range(27) for m in modes]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists() or
                manifest['seed']!=splits[split][0] or manifest['block']!='paired' or
                manifest['recordings']!=names or manifest['reach_model_sha256']!=model):
            raise ValueError('Incomplete panel or model mismatch')
        for i in range(27):
            arms = {}
            for mode in modes:
                log,z = load(folder/f'{mode}-{i:03d}',files,root)
                arms[mode] = trial(net,split,i,mode,log,z)
                absent = np.flatnonzero(~np.isfinite(z['observed'][-1]).all(axis=1))
                if len(absent):
                    terminal_gaps.append(dict(split=split,case=i,mode=mode,status=log['status'],
                                              pushes=len(z['actions']),missing_bodies=absent.tolist()))
                if mode=='v112':
                    goal,initial = z['goal'],z['state'][0,:,:2]
                else:
                    np.testing.assert_array_equal(goal,z['goal'])
                    np.testing.assert_allclose(initial,z['state'][0,:,:2],atol=.0001,rtol=0.)
            for push in (3,4):
                if any(push in arm for arm in arms.values()):
                    rows.append(dict(split=split,case=i,push=push,**{m:arms[m].get(push) for m in modes}))
    stats = {mode:stages(rows,mode) for mode in modes}
    stats['full']['by_family'] = {s:stages([r for r in rows if r['split']==s],'full')
                                  for s in robot.FAMILIES}
    stats['paired'] = paired(rows)
    report = dict(model=model,inputs=files,summary=stats,terminal_gaps=terminal_gaps,cases=rows)
    if publish:
        save(path,report)
    else:
        compare(report,read(path),'Remaining budget audit')
    print(stats['full']['all']['early'],stats['paired']['matched'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=lambda p:Path(p).resolve(),nargs='?',default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
