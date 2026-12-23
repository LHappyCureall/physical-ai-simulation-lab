"""V78 historical labels. Future physics traces never enter controller inputs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from continual_lab.score_events import contact_count
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from stage_lab import robot as previous, windows as base


DIR = previous.ROOT.parent/'drive'/'world'
INPUTS = ('obs','commands','guide','props','tiles','count')
OUTPUTS = ('actual','momentum','h')
HISTORY = ('terminal','budget','clearance','fork','cycle','stage')


def labels(state, inertia, ticks, contacts, hz):
    """World-frame spin impulses while two bodies touch and attenuation after peak."""
    if hz != 240 or len(state) != len(contacts)+1 or len(state)-1 != ticks[-1]:
        raise ValueError('Unexpected contact clock')
    rot = Rotation.from_quat(state[:,:,3:7].reshape(-1,4)).as_matrix().reshape(-1,3,3,3)
    L = (rot@inertia@rot.swapaxes(-1,-2)@state[:,:,10:13,None])[...,0]
    transfer = np.diff(L,axis=0)
    out = []
    for a,b in zip(ticks,ticks[1:]):
        pair = contacts[a:b,0,1:].astype(float)
        active = pair > 1.e-7
        hit = active.any(1)
        # Count target only once under simultaneous impacts. Each neighbor
        # contributes its own net angular momentum change on active ticks.
        target = transfer[a:b,0][hit].sum(0)
        neighbors = transfer[a:b,1:][active].sum(0)
        speed = np.linalg.norm(state[a:b,0,10:13],axis=1)
        peak = a+int(speed.argmax())
        z = L[peak:b,0,2]
        # Track persistence of signed angular momentum and reversals.
        after = [z[min(j,len(z)-1)] for j in (6,12,24)]
        out.append(np.r_[pair.sum(),contact_count(contacts[a:b]),target,neighbors,
                         after,state[a+1:b+1,0,12].sum()/hz])
    return np.asarray(out)


def dynamics(stem):
    I = np.asarray(read(stem.with_suffix('.json'))['properties']['inertias_kg_m2']).reshape(3,3,3)
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        return labels(z['state'].astype(float),I,z['ticks'],z['contact'],int(z['hz']))


def expand(items, stem, key):
    trace = dynamics(stem)
    if len(items) != max(len(trace)-1,0):
        raise ValueError('Window count mismatch')
    for k,item in enumerate(items,1):
        n = len(trace)-k
        if int(item['h'])!=n:
            raise ValueError('Misaligned labels')
        data = trace[k+np.minimum(np.arange(4),n-1)]
        yield dict(**item,trace=data,key=key)


def extension(root, split, cache, hashes):
    folder = root/'paired'/split
    layout = base._scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])[2]
    for i in range(27):
        stem = folder/f'full-{i:03d}'
        for ext in ('.npz','.json'):
            path = stem.with_suffix(ext)
            hashes[path.relative_to(root.parent).as_posix()] = digest(path)
        yield from expand(list(base.examples(stem,layout,cache)),stem,f'{root.name}/{split}/{i:03d}')


def records():
    folder = previous.WORLD.parent
    manifest = read(folder/'windows.json')
    if digest(folder/'windows.npz')!=manifest['windows']:
        raise ValueError('V74 training windows changed')
    hashes = manifest['files'].copy()
    with np.load(folder/'windows.npz',allow_pickle=False) as z:
        source = dict(z)
    rows = []
    for key in dict.fromkeys(source['key'].tolist()):
        group, split, number = key.split('/')
        if group not in HISTORY[:-1]:
            raise ValueError('Unexpected archive')
        stem = previous.ROOT.parent/group/'paired'/split/f'full-{number}'
        for ext in ('.npz','.json'):
            f = stem.with_suffix(ext)
            if digest(f)!=hashes[f.relative_to(previous.ROOT.parent).as_posix()]:
                raise ValueError(f'Changed source {f}')
        idx = np.flatnonzero(source['key']==key)
        items = [{k:source[k][i] for k in INPUTS+OUTPUTS} for i in idx]
        rows.extend(expand(items,stem,key))
    print('V74 history',len(rows),flush=True)
    cache = base.planner.load_models(previous.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=2))
    try:
        for split in previous.FAMILIES:
            rows.extend(extension(previous.ROOT,split,cache,hashes))
            print('V76',split,len(rows),flush=True)
    finally:
        cache['engine'].close()
    data = {k:np.array([r[k] for r in rows]) for k in rows[0]}
    data['train'] = np.array([int(k.split('/')[-1]) < (46 if k.startswith('terminal/') else 22)
                              for k in data['key']])
    np.testing.assert_array_equal(source['train'],data['train'][:len(source['key'])])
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
        compare(dict(**meta,windows=digest(dst)),read(path),'windows')
        with np.load(dst,allow_pickle=False) as z:
            for name,values in data.items():
                if values.dtype.kind=='f':
                    np.testing.assert_allclose(z[name],values,atol=1.e-7,rtol=0.)
                else:
                    np.testing.assert_array_equal(z[name],values)
    print(meta['counts'])


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    build(**vars(cli.parse_args()))
