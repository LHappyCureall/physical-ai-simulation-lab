"""V173. Fit on archived stops, then audit settled offsets on a separate paired panel."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from belief_lab import vision as parent
from carry_lab import rebuild
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from steady_lab import vision
from . import runout


def checked(path,root,index):
    if digest(path)!=index[path.relative_to(root).as_posix()]:
        raise ValueError('Changed runout source '+str(path))
    return path


def isolation(files):
    """V169 retained no branch images after the cap. Use the common onset frame only."""
    root = runout.ROOT.parents[1]/'pulse/isolate'
    path = root/'audit.json'
    files['pulse/isolate/audit.json'] = digest(path)
    manifest = read(path)
    labels = {}
    for row in manifest['rows']:
        key = row['split'],row['case'],row['push']
        tape = root/row['split']/f"limited-{row['case']:03d}.npz"
        with np.load(checked(tape,root,manifest['files']),allow_pickle=False) as z:
            if z['targets'][0,0]!=row['onset']:
                raise ValueError('Changed brake onset')
            labels[key] = row['onset'],z['state'][-1,0,:2]
    if len(labels)!=16:
        raise ValueError('Incomplete V169 intervention labels')
    return labels


def replay(z,meta,k,index,net,*,branch=None,ordinary=False,live=False):
    """Recreate the causal estimator first. Attach the physical endpoint afterwards."""
    cmd = z['actions'][k]
    start = z['observed'][k]
    a,b = z['ticks'][k:k+2]
    first = a+np.flatnonzero(z['phase'][a:b]==2)[0]
    pred = np.asarray(meta['plans'][k]['predicted'][0])
    tracker,flt,ctrl = rebuild.Tracker(),vision.Filter(),runout.Estimator(net)
    last = np.zeros(2)
    rows = []
    for i,e in enumerate(meta['events'][k],index):
        t = int(z['servo_ticks'][i])
        tick = int(t-first)
        if tick!=e['tick'] or not a<=t<b:
            raise ValueError('Changed camera clock')
        measured = flt.update(z['servo_pose'][i],start,cmd,tick)
        bridge = tracker.update(measured,start,cmd,pred,tick)
        delta = z['servo_delta'][i]
        if branch is not None:
            latch = t==branch[0]
        elif ordinary:
            latch = tick>=runout.HZ*cmd[4]-16.
        else:
            latch = e['stop_latched']
        event = dict(stop_latched=latch)
        out = ctrl.update(measured,bridge,start,z['observed'][0],z['goal'],cmd,pred,tick,
                          last,delta,event,{},flt.report)
        last = delta
        if live:
            compare(out,e['runout173'],'Recorded runout')
        if out is None:
            continue
        rows.append(dict(sample=ctrl.sample,band=ctrl.band,gap=ctrl.gap,out=out))
        if branch is not None:
            break
    if branch is not None and len(rows)!=1:
        raise ValueError('Missing common onset observation')
    final = z['state'][b,0,:2] if branch is None else branch[1]
    target = runout.basis(cmd)@(1000.*(z['goal']-final))
    for row in rows:
        row.update(actual=target,move=row['gap']-target)
    return rows


def panel(root,block,files,net,*,limited=None,live=False):
    path = root/'scores/sources.json'
    files[root.name+'/scores/sources.json'] = digest(path)
    index = read(path)
    groups = {}
    logs = sorted((root/block).glob('*/full-*.json'))
    if len(logs)!={'paired':108,'gate':24,'ablate':12}[block]:
        raise ValueError('Incomplete '+block+' panel')
    for log in logs:
        meta = read(checked(log,root,index))
        trace = checked(log.with_suffix('.npz'),root,index)
        if (log.parent.name!=meta['split'] or meta['mode']!='full' or
                log.stem!=f"full-{meta['case']:03d}"):
            raise ValueError('Wrong runout layout')
        if limited is None and not live and not any(e['stop_latched'] for s in meta['events'] for e in s):
            continue
        with np.load(trace,allow_pickle=False) as f:
            z = {k:f[k] for k in ('actions','observed','goal','ticks','state','phase',
                                   'servo_pose','servo_ticks','servo_delta')}
        i = 0
        for k,events in enumerate(meta['events']):
            if not events:
                continue
            key = meta['split'],meta['case'],k+1
            branch = limited.get(key) if limited is not None else None
            ordinary = limited is not None and branch is None
            if not ordinary or meta['plans'][k]['horizon']['body']==0:
                rows = replay(z,meta,k,i,net,branch=branch,ordinary=ordinary,live=live)
                if rows:
                    groups[key] = rows
            i += len(events)
        if i!=len(z['servo_ticks']):
            raise ValueError('Missing runout exposure')
    return groups


def fit(groups,limited):
    """One weight per stroke. Downweight ordinary deceleration as a transfer example."""
    rows,weight = [],[]
    for key,frames in groups.items():
        good = [r for r in frames if r['out']['supported']]
        for r in good:
            rows.append(r)
            weight.append((1. if key in limited else .05)/len(good))
    x = np.stack([r['sample'][1] for r in rows])
    y = np.stack([r['move']-r['sample'][0] for r in rows])
    w = np.asarray(weight)
    for _ in range(12):
        gram = np.einsum('nji,njk,n->ik',x,x,w)
        rhs = np.einsum('nji,nj,n->i',x,y,w)
        beta = np.linalg.solve(gram+2.*np.eye(runout.WIDTH),rhs)
        err = np.linalg.norm(x@beta-y,axis=1)
        w = np.minimum(1.,3./np.maximum(err,1.e-9))*weight
    return beta


def calibrate(groups,net):
    """75th percentile of supported error by motion phase, pooled for small bins."""
    bins = [[],[],[]]
    for frames in groups.values():
        for r in frames:
            if r['out']['supported']:
                err = np.linalg.norm(r['move']-runout.predict(net,r['sample']))
                bins[r['band']].append(err)
    pooled = sum(bins,[])
    return np.array([max(.75,np.percentile(v if len(v)>=4 else pooled,75)) for v in bins])


def metrics(rows,net):
    result = dict(frames=len(rows))
    if not rows:
        return result
    actual = np.stack([r['actual'] for r in rows])
    gap = np.stack([r['gap'] for r in rows])
    moved = np.stack([runout.predict(net,r['sample']) for r in rows])
    prior = np.stack([r['sample'][0] for r in rows])
    distance = np.linalg.norm(actual,axis=1)
    for name,pred in [('stationary',gap),('slide',gap-prior),('learned',gap-moved)]:
        err = np.linalg.norm(pred-actual,axis=1)
        mae = np.abs(np.linalg.norm(pred,axis=1)-distance)
        result[name] = dict(vector_mm=float(err.mean()),p95_mm=float(np.percentile(err,95)),
                            distance_mae_mm=float(mae.mean()))
    request = np.array([r['out']['request'] for r in rows])
    result.update(outside_10mm=int((distance>10.).sum()),requests=int(request.sum()),
                  requests_inside_10mm=int((request & (distance<=10.)).sum()))
    return result


def score(groups,net):
    result = dict(strokes=len(groups))
    for name,i in [('onset',0),('last',-1)]:
        rows = [frames[i] for frames in groups.values()]
        result[name] = dict(all=metrics(rows,net),
                            supported=metrics([r for r in rows if r['out']['supported']],net))
    result['events'] = []
    for (split,case,push),frames in groups.items():
        row = frames[-1]
        result['events'].append(dict(split=split,case=case,push=push,frames=len(frames),
                                     actual_gap_mm=float(np.linalg.norm(row['actual'])),
                                     **row['out']))
    return result


def run(publish=False,audit=False,root=None):
    files = dict(parent=digest(parent.WEIGHTS),filter=digest(vision.WEIGHTS),
                 bridge=digest(rebuild.WEIGHTS))
    if audit:
        root = runout.ROOT.parent if root is None else root
        path = root/'scores/runout.json'
        net = runout.load()
        groups = panel(root,'paired',files,net,live=True)
        result = dict(live=score(groups,net))
    else:
        if root is not None:
            raise ValueError('Fixed historical sources only')
        path = runout.ROOT/'fit.json'
        if publish and (path.exists() or runout.WEIGHTS.exists()):
            raise FileExistsError(path)
        base = runout.ROOT.parents[1]
        net = dict(beta=np.zeros(runout.WIDTH),scale=np.ones(3))
        limited = isolation(files)
        train = panel(base/'carry','paired',files,net,limited=limited)
        if not limited.keys()<=train.keys():
            raise ValueError('Missing physical intervention')
        net['beta'] = fit(train,limited)
        calibration = {}
        for name in ('gate','ablate'):
            part = panel(base/'pulse',name,files,net)
            calibration.update({(name,*key):v for key,v in part.items()})
        net['scale'] = calibrate(calibration,net)
        groups = panel(base/'pulse','paired',files,net)
        result = dict(limited_strokes=len(limited),ordinary_strokes=len(train)-len(limited),
                      training_frames=sum(r['out']['supported'] for s in train.values() for r in s),
                      calibration_strokes=len(calibration),scale_mm=net['scale'].tolist(),
                      historical=score(groups,net))
        if publish:
            path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(runout.WEIGHTS,**net)
        for k,v in runout.load().items():
            np.testing.assert_allclose(v,net[k],atol=1.e-10,rtol=0.)
    result.update(sources=files,weights=digest(runout.WEIGHTS))
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,result)
    else:
        compare(result,read(path),'V173 runout')
    print('V173',len(groups),net['scale'],result['live' if audit else 'historical']['last'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--audit',action='store_true')
    cli.add_argument('root',type=Path,nargs='?')
    run(**vars(cli.parse_args()))
