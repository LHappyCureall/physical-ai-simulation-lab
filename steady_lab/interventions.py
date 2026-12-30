"""V153. Pair independently executed alternatives only after verifying the full prefix."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import numpy as np

from belief_lab.returns_fit import sequence
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from repeat_lab.score import checkpoint,load,physical
from unified_lab.arm_score import _scan
from . import branches as b


def history(z,log,k):
    """Fingerprint the probe and every physical and observation sample through k pushes."""
    key = sha256(checkpoint(z,log).encode('ascii'))
    if k not in (1,2) or len(z['actions'])<k:
        raise ValueError('Missing fork state')
    stop = int(z['ticks'][k])
    lengths = {p:stop+1 for p in ('state','tcp','q')}
    lengths.update({p:stop for p in ('paddle','contact','phase','command_id')})
    lengths.update(actions=k,ticks=k+1,observed=k+1,rgb=k+1,depth=k+1)
    for clock in ('servo','pre','aux'):
        n = int((z[clock+'_ticks']<stop).sum())
        for p in z:
            if p.startswith(clock+'_') and p not in ('aux_K','aux_T'):
                lengths[p] = n
    for name,n in sorted(lengths.items()):
        a = z[name][:n]
        if len(a)!=n:
            raise ValueError('Missing prefix rows')
        key.update(f'{name} {a.dtype.str} {a.shape}'.encode('ascii'))
        key.update(a.tobytes())
    return key.hexdigest()


def pair(folder,meta,scan,index,source,k,files):
    split = 'high'
    path = b.old.ROOT/'paired/high'/f'full-{source:03d}'
    for ext in ('.json','.npz'):
        f = path.with_suffix(ext)
        files['source/'+f.name] = digest(f)
    archive = load(path,(split,source,'full'))
    key = history(*archive,k)
    layout = b.old.protocol('paired')[2](split)[source]
    rows,actions = [],[]
    for side in (0,1):
        j = index*2+side
        z,log = load(folder/f'full-{j:03d}',(split,j,'full'))
        physical(z,log,layout,meta,scan)
        if history(z,log,k)!=key:
            raise ValueError('Physical or sensory prefix no longer matches V152')
        p = log['plans'][k]
        opts = b.options(p)
        if not opts or p['experiment']!=dict(choices=opts,assigned=opts[side],source=source,side=side,push=k+1):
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
        rows.append(dict(**r['stats'],command=action.tolist(),body=int(p['horizon']['body']),
                         x=r['x'][k-1].tolist(),value=float(r['g'][k-1]),
                         future=len(z['actions'])-k,trajectory_mm=[
                            float(1000*np.linalg.norm(x-z['goal'])) for x in z['state'][z['ticks'][k:],0,:2]]))
    distance = float(1000*np.linalg.norm(actions[0]-actions[1])) if len(actions)==2 else None
    ok = distance is not None and distance>=2. and rows[0]['body']==rows[1]['body']
    return dict(source=source,push=k+1,index=index,prefix=key,tick=int(archive[0]['ticks'][k]),
                separation_mm=distance,holdout=source in b.HOLDOUT,eligible=ok,arms=rows if ok else [])


def records(root):
    files,rows = {},[]
    for which,k in b.FORKS.items():
        folder = root/which/'high'
        meta = read(folder/'manifest.json')
        ids = b.schedule(which)
        expected = [f'full-{2*i+j:03d}' for i in range(b.N) for j in ([0,1] if i%2==0 else [1,0])]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or meta['ids']!=ids or meta['stage']!=which or meta['recordings']!=expected
                or meta['hz']!=240 or meta['split']!='high'):
            raise ValueError('Stage, order or capture mismatch')
        for f in sorted(folder.iterdir()):
            if f.suffix in ('.json','.npz'):
                files[f.relative_to(root).as_posix()] = digest(f)
        scan = _scan(folder/'scan.npz',meta['scan_sha256'])
        for idx,source in enumerate(ids):
            rows.append(pair(folder,meta,scan,idx,source,k,files))
    if len({r['prefix'] for r in rows})!=2*b.N:
        raise ValueError('Reused decision state')
    return dict(files=files,rows=rows)


def audit(root=b.ROOT,publish=False):
    result = records(root)
    path = root/'audit.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,result)
    else:
        compare(result,read(path),'V153 branch archive')
    for k in (2,3):
        rows = [r for r in result['rows'] if r['push']==k and r['eligible']]
        print('Push',k,len(rows),'pairs',sum(r['holdout'] for r in rows),'held out, passes',
              [sum(r['arms'][j]['success'] for r in rows) for j in (0,1)])
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=b.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
