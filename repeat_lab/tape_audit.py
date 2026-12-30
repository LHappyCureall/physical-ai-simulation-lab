"""Compare identical joint commands, explicit readback, impulses and swept poses."""
from argparse import ArgumentParser
from pathlib import Path
from itertools import combinations
import json
import numpy as np
from object_lab.observations import digest
from pose_lab.audit import read, compare
from brake_lab import robot
from .reset import verify

ROOT = robot.ROOT.parent/'repeat'
ORDER = ['live','direct','isolated','isolated','direct','direct','isolated']
KEYS = ('state','q','tcp','contact','paddle')


def distance(x,y):
    a = x['state'].astype(float)
    b = y['state'].astype(float)
    delta = 1000*np.linalg.norm(a[:,:,:3]-b[:,:,:3],axis=-1)
    u,v = (q/np.linalg.norm(q,axis=-1,keepdims=True) for q in (a[:,:,3:7],b[:,:,3:7]))
    angle = np.rad2deg(4*np.arcsin(.5*np.minimum(np.linalg.norm(u-v,axis=-1),np.linalg.norm(u+v,axis=-1))))
    def impulses(r):
        return np.c_[r['paddle'],r['contact'][:,0,1:],r['contact'][:,1,2]].astype(float)
    raw,other = impulses(x),impulses(y)
    hits = np.flatnonzero(np.any((raw>1.e-6)!=(other>1.e-6),axis=1))
    return dict(exact=all(np.array_equal(x[k],y[k]) for k in KEYS),
                impulses_equal=bool(np.array_equal(raw,other)),
                max_mm=float(delta.max()),final_mm=float(delta[-1].max()),
                max_deg=float(angle.max()),impulse_l1_Ns=float(np.abs(raw-other).sum()),
                different_contact_ticks=len(hits),first_mismatch=int(hits[0]) if len(hits) else None)


def streams(data,snap,drive):
    out = []
    for i,cmd in enumerate(data['drive']):
        np.testing.assert_array_equal(cmd,drive)
        init = {k:data['init_'+k][i] for k in snap}
        verify(snap,init)
        np.testing.assert_array_equal(init['state'],data['state'][i,0])
        row = {k:data[k][i] for k in KEYS}
        if any(len(v)!=len(cmd)+int(k not in ('contact','paddle')) or not np.isfinite(v).all()
               for k,v in row.items()):
            raise ValueError('Inconsistent clock or nonfinite stream')
        out.append(row)
    return out


def audit(root=ROOT,publish=False):
    rows,files = [],{}
    for split in robot.FAMILIES:
        for block,order in [('tapes',ORDER),('cold',['cold']*3)]:
            folder = root/block/split
            m = read(folder/'manifest.json')
            if (m['order']!=order or m['split']!=split or m['hz']!=240 or
                    (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()):
                raise ValueError('Incomplete panel')
        for i,(initial,goal,props) in enumerate(robot.protocol('ablate')[2](split)):
            src = robot.ROOT/'ablate'/split/f'full-{i:03d}.json'
            paths = [root/'tapes'/split/f'tape-{i:03d}.npz',root/'cold'/split/f'cold-{i:03d}.npz']
            for path in paths:
                files[path.relative_to(root).as_posix()] = digest(path)
            with np.load(paths[0]) as f,np.load(paths[1]) as g:
                a,b = dict(f),dict(g)
            for k,v in zip(('initial','goal','props','commands'),(initial,goal,props,read(src)['actions'][:2])):
                np.testing.assert_array_equal(a[k],v)
            snap = {k[5:]:v[0] for k,v in a.items() if k.startswith('init_')}
            drive = a['drive'][0]
            if len(a['drive'])!=7 or len(b['drive'])!=3 or not np.isfinite(drive).all():
                raise ValueError('Missing tapes')
            traces = streams(a,snap,drive)+streams(b,snap,drive)
            record = dict(split=split,case=i,ticks=len(drive),source=digest(src),
                          cold_readback=verify(snap,{k:b['init_'+k][0] for k in snap}))
            for name,indices in [('direct',[1,4,5]),('isolated',[2,3,6]),('cold',[7,8,9])]:
                pairs = [distance(traces[j],traces[k]) for j,k in combinations(indices,2)]
                record[name] = dict(all_exact=all(r['exact'] for r in pairs),
                                    pairs=pairs,vs_live=distance(traces[0],traces[indices[0]]))
            rows.append(record)
    summary = {}
    for name in ('direct','isolated','cold'):
        sample = [p for row in rows for p in row[name]['pairs']]
        summary[name] = dict(exact_layouts=sum(r[name]['all_exact'] for r in rows),
                             equal_impulses=sum(p['impulses_equal'] for p in sample),
                             peak_mm=max(p['max_mm'] for p in sample),peak_deg=max(p['max_deg'] for p in sample),
                             exact_vs_live=sum(r[name]['vs_live']['exact'] for r in rows),
                             peak_vs_live_mm=max(r[name]['vs_live']['max_mm'] for r in rows))
    result = dict(hz=240,summary=summary,rows=rows,files=files)
    dest = root/'tapes.json'
    if publish:
        with dest.open('x',encoding='utf8',newline='\n') as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        compare(result,read(dest),'tapes')
    print(summary)
    return result


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--publish',action='store_true')
    audit(**vars(p.parse_args()))
