"""V174. Pair independently executed alternatives only after verifying the full prefix."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from belief_lab.returns_fit import sequence
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from repeat_lab.score import load,physical
from unified_lab.arm_score import _scan
from steady_lab.interventions import history
from . import branches as b


def motion(z,k):
    """Compute the cumulative drift and signed progress at each subsequent stop."""
    state = z['state'][:,:,:2].astype(float)
    direction = z['goal']-state[0,0]
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm<=0.:
        raise ValueError('Undefined reference direction')
    u = direction/norm
    axes = np.stack((u,[-u[1],u[0]]))
    peaks = np.maximum.accumulate(1000.*np.linalg.norm(state[:,1:]-state[0,1:],axis=-1).max(axis=1))
    rows = []
    # A later approach can abort before a new command is issued. Include its
    # withdrawal in the final outcome without inventing an extra action.
    stops = np.array(z['ticks'][k+1:],copy=True)
    if len(stops):
        stops[-1] = len(state)-1
    for j,t in enumerate(stops,k+1):
        error = 1000.*(z['goal']-state[t,0])
        forward,left = axes@error
        rows.append(dict(push=j,tick=int(t),along_mm=float(forward),side_mm=float(left),
                         gap_mm=float(np.linalg.norm(error)),peak_mm=float(peaks[t])))
    if not rows or not np.isfinite([v for r in rows for v in r.values()]).all():
        raise ValueError('Incomplete continuation')
    return rows


def pair(folder,meta,scan,index,source,k,files,split,repeat):
    path = b.old.ROOT/'paired'/split/f'full-{source:03d}'
    for ext in ('.json','.npz'):
        f = path.with_suffix(ext)
        files['source/'+split+'/'+f.name] = digest(f)
    archive = load(path,(split,source,'full'))
    key = history(*archive,k)
    layout = b.old.protocol('paired')[2](split)[source]
    rows,actions = [],[]
    for side in (0,1):
        j = index*2+side
        z,log = load(folder/f'full-{j:03d}',(split,j,'full'))
        physical(z,log,layout,meta,scan)
        if history(z,log,k)!=key:
            raise ValueError('Physical or sensory prefix no longer matches V172')
        p = log['plans'][k]
        opts = b.options(p)
        if not opts or p['experiment']!=dict(choices=opts,assigned=opts[side],source=source,repeat=repeat,side=side,push=k+1):
            raise ValueError('Modified intervention')
        if len(z['actions'])<=k or opts[side]!=p['descent128']['selected']:
            continue
        action = z['actions'][k]
        if not np.array_equal(action,p['horizon']['finalists'][opts[side]]['commands'][0]):
            raise ValueError('Wrong intervention executed')
        actions.append(action[:4])
        r = sequence(z,log)
        if int(r['x'][k-1,0])!=5-k:
            raise ValueError('Wrong remaining horizon')
        steps = motion(z,k)
        np.testing.assert_allclose([steps[-1]['gap_mm'],steps[-1]['peak_mm']],
                                   [r['stats']['final_mm'],r['stats']['peak_mm']],atol=1.e-6,rtol=0.)
        rows.append(dict(steps=steps,**r['stats'],command=action.tolist(),body=int(p['horizon']['body']),
                         x=r['x'][k-1].tolist(),value=float(r['g'][k-1]),
                         future=len(z['actions'])-k,trajectory_mm=[
                            float(1000*np.linalg.norm(z['state'][z['ticks'][k],0,:2]-z['goal'])),
                            *(step['gap_mm'] for step in steps)]))
    distance = float(1000*np.linalg.norm(actions[0]-actions[1])) if len(actions)==2 else None
    ok = distance is not None and distance>=2. and rows[0]['body']==rows[1]['body']
    return dict(split=split,repeat=repeat,source=source,push=k+1,index=index,prefix=key,tick=int(archive[0]['ticks'][k]),
                separation_mm=distance,holdout=b.schedule(split).index(source)%4==3,eligible=ok,arms=rows if ok else [])


def records(root):
    files,rows = {},[]
    k = 2
    for split in b.FAMILIES:
        folder = root/split
        meta = read(folder/'manifest.json')
        ids = b.jobs(split)
        expected = [f'full-{2*i+j:03d}' for i,pairing in enumerate(ids) for j in b.order(i,*pairing)]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or meta['ids']!=list(map(list,ids)) or meta['stage']!='third' or meta['recordings']!=expected
                or meta['hz']!=240 or meta['split']!=split):
            raise ValueError('Stage, order or capture mismatch')
        for f in sorted(folder.iterdir()):
            if f.suffix in ('.json','.npz'):
                files[f.relative_to(root).as_posix()] = digest(f)
        scan = _scan(folder/'scan.npz',meta['scan_sha256'])
        for idx,(source,repeat) in enumerate(ids):
            rows.append(pair(folder,meta,scan,idx,source,k,files,split,repeat))
    first = {(r['split'],r['source']):r for r in rows if not r['repeat']}
    count = sum(len(b.schedule(split)) for split in b.FAMILIES)
    if not count or len(first)!=count or len(rows)!=count*b.REPEATS or len({r['prefix'] for r in first.values()})!=count:
        raise ValueError('Missing or reused decision')
    repeats = []
    for r in rows:
        if not r['repeat']:
            continue
        prev = first[r['split'],r['source']]
        if r['prefix'] != prev['prefix'] or r['holdout'] != prev['holdout']:
            raise ValueError('Repeat mismatch')
        if prev['eligible'] and r['eligible']:
            for a,c in zip(prev['arms'],r['arms'],strict=True):
                np.testing.assert_array_equal(a['command'],c['command'])
                repeats.append(dict(split=r['split'],source=r['source'],same=a['success']==c['success'],
                                    value_difference=abs(a['value']-c['value']),
                                    endpoint_difference_mm=abs(a['final_mm']-c['final_mm'])))
    # Replications share both interventions. A missing arm never becomes a zero return.
    if len(repeats)!=2*sum(all(t['eligible'] for t in rows if (t['split'],t['source'])==key)
                          for key in first):
        raise ValueError('Incomplete replication count')
    return dict(files=files,rows=rows,repeats=repeats)


def audit(root=b.ROOT,publish=False):
    result = records(root)
    path = root/'audit.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,result)
    else:
        compare(result,read(path),'V174 branch archive')
    for split in b.FAMILIES:
        rows = [r for r in result['rows'] if r['split']==split and not r['repeat'] and r['eligible']]
        print(split,len(rows),'pairs',sum(r['holdout'] for r in rows),'held out, passes',
              [sum(r['arms'][j]['success'] for r in rows) for j in (0,1)])
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=b.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
