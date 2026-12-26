"""Reconstruct signed angular impulse balances for V56 through V80."""
from argparse import ArgumentParser
import numpy as np
from scipy.spatial.transform import Rotation

from drive_lab import robot as previous
from drive_lab.windows import INPUTS, OUTPUTS, HISTORY as PAST, extension as archived, base
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare

HISTORY = (*PAST, 'drive')
DIR = previous.ROOT.parent/'bound'/'world'


def balance(state, inertia, masses, ticks, hz):
    """Return target spin, rest of system and net external impulse increments."""
    if hz != 240 or ticks[0] != 0 or ticks[-1] != len(state)-1 or np.any(np.diff(ticks)<=0):
        raise ValueError('Unexpected physics clock')
    rows = []
    for a,b in zip(ticks,ticks[1:]):
        w = state[a:b,0,10:13]
        peak = a+np.linalg.norm(w,axis=1).argmax()
        frame = state[np.minimum(peak+np.array([0,6,12,24]),b-1)]
        R = Rotation.from_quat(frame[...,3:7].reshape(-1,4)).as_matrix().reshape(4,3,3,3)
        spin = (R@inertia@R.swapaxes(-1,-2)@frame[...,10:13,None])[...,2,0]
        # The inertial origin is fixed at the target position at peak spin.
        r = frame[...,:3]-frame[0,0,:3]
        orbital = np.cross(r,frame[...,7:10]*masses[:,None])[...,2]
        target = spin[:,0]
        rest = spin[:,1:].sum(1)+orbital.sum(1)
        rows.append(np.stack([np.diff(target),np.diff(rest),np.diff(target+rest)],-1))
    return np.asarray(rows)


def labels(stem):
    p = read(stem.with_suffix('.json'))['properties']
    inertia = np.asarray(p['inertias_kg_m2']).reshape(3,3,3)
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        return balance(z['state'].astype(float),inertia,np.asarray(p['masses_kg']),z['ticks'],int(z['hz']))


def extend(items, stem):
    table = labels(stem)
    for k,row in enumerate(items,1):
        n = len(table)-k
        if row['h']!=n:
            raise ValueError('Incorrect window length')
        inc = table[k+np.minimum(np.arange(4),n-1)]
        # Independent reconstruction check against V78 labels.
        tail = row['momentum'][:,2:3]+inc[:,:,0].cumsum(1)
        np.testing.assert_allclose(tail,row['trace'][:,8:11],atol=1.e-9)
        yield dict(**row,balance=inc)


def extension(root,split,cache,hashes):
    items = {}
    for row in archived(root,split,cache,hashes):
        items.setdefault(row['key'],[]).append(row)
    for key,group in items.items():
        yield from extend(group,root/'paired'/split/('full-'+key.split('/')[-1]))


def records():
    folder = previous.WORLD.parent
    manifest = read(folder/'windows.json')
    if digest(folder/'windows.npz')!=manifest['windows']:
        raise ValueError('Changed V78 inputs')
    hashes = manifest['files'].copy()
    with np.load(folder/'windows.npz',allow_pickle=False) as z:
        src = dict(z)
    rows = []
    for key in dict.fromkeys(src['key'].tolist()):
        group,split,i = key.split('/')
        if group not in PAST:
            raise ValueError('Unexpected archive')
        stem = previous.ROOT.parent/group/'paired'/split/f'full-{i}'
        for ext in ('.json','.npz'):
            path = stem.with_suffix(ext)
            if digest(path)!=hashes[path.relative_to(previous.ROOT.parent).as_posix()]:
                raise ValueError('Archive changed')
        fields = INPUTS+OUTPUTS+('trace','key')
        items = [{k:src[k][i] for k in fields} for i in np.flatnonzero(src['key']==key)]
        rows.extend(extend(items,stem))
    print('V78 sources',len(rows),flush=True)
    cache = base.planner.load_models(previous.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=2))
    try:
        for s in previous.FAMILIES:
            rows.extend(extension(previous.ROOT,s,cache,hashes))
            print('V80',s,len(rows),flush=True)
    finally:
        cache['engine'].close()
    data = {k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    data['train'] = np.array([int(k.split('/')[-1])<(46 if k.startswith('terminal/') else 22)
                              for k in data['key']])
    np.testing.assert_array_equal(src['train'],data['train'][:len(src['key'])])
    counts = {}
    for group,mask in [('train',data['train']),('hold',~data['train'])]:
        counts[group] = dict(layouts=len(set(data['key'][mask])),
                             windows=[int((data['h'][mask]>=j).sum()) for j in range(1,5)])
    return data,dict(files=hashes,prior=manifest['windows'],counts=counts)


def build(publish=False):
    dst,path = DIR/'windows.npz',DIR/'windows.json'
    if publish and (dst.exists() or path.exists()):
        raise FileExistsError(dst)
    data,meta = records()
    if publish:
        DIR.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dst,**data)
        save(path,dict(**meta,windows=digest(dst)))
    else:
        compare(dict(**meta,windows=digest(dst)),read(path),'V82 windows')
        with np.load(dst,allow_pickle=False) as z:
            for k,v in data.items():
                if v.dtype.kind=='f':
                    np.testing.assert_allclose(v,z[k],atol=1.e-7,rtol=0.)
                else:
                    np.testing.assert_array_equal(v,z[k])
    print(meta['counts'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    build(**vars(cli.parse_args()))
