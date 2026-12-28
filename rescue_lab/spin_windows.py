"""V111. Freeze V108 and earlier post-probe windows and attach causal RGB-D histories."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from anchor_lab import robot as v108
from anchor_lab.spin_windows import masks as prior_masks,phases
from bound_lab.windows import extension,base
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare


DIR = v108.ROOT.parent/'rescue'/'world'
SOURCE = v108.WORLD.parent/'windows.npz'
OFFSETS = np.arange(-24,25,6)


def masks(data):
    old = prior_masks(data)
    new = np.char.startswith(data['key'],'anchor/')
    return dict(fit=old['fit'] & ~new,tune=(old['tune'] | old['calibration']) & ~new,
                calibration=new)


def trajectory(stem):
    p = read(stem.with_suffix('.json'))['properties']
    inertia = np.asarray(p['inertias_kg_m2'][0]).reshape(3,3)
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        t,u,obs,hand = [z[k] for k in ('ticks','actions','observed','paddle')]
        frames = z['state'][:,0].astype(float)
        if int(z['hz'])!=240 or len(t)!=len(u)+1 or t[-1]+1!=len(frames):
            raise ValueError('Invalid measurement clock')
    R = Rotation.from_quat(frames[:,3:7]).as_matrix()
    spin = (R@inertia@R.swapaxes(-1,-2)@frames[:,10:13,None])[:,2,0]*1000.
    profiles,impulses = [],[]
    for a,b in zip(t[:-1],t[1:],strict=True):
        peak = a+np.linalg.norm(frames[a:b,10:13],axis=-1).argmax()
        profiles.append(spin[np.clip(peak+OFFSETS,a,b-1)])
        impulses.append(float(hand[a:b].sum(dtype=float)))
    return np.asarray(profiles),u,obs,np.asarray(impulses)


def aligned(data,h):
    profiles,actions,obs,hand = data
    n = len(actions)-h
    if not 1<=n<=4 or not 1<=h<=4:
        raise ValueError('Invalid number of prior actions')
    ix = np.minimum(np.arange(4),n-1)
    return dict(past=obs[ix],moves=actions[ix],seen=obs[ix+1],impulses=hand[ix],
                completed=n,previous=profiles[ix,4],profile=profiles[n+np.minimum(np.arange(4),h-1)])


def histories(combined,files):
    cache,items = {},[]
    for i,key in enumerate(combined['key']):
        group,split,number = key.split('/')
        if key not in cache:
            stem = v108.ROOT.parent/group/'paired'/split/f'full-{number}'
            for ext in ('.json','.npz'):
                path = stem.with_suffix(ext)
                if digest(path)!=files[path.relative_to(v108.ROOT.parent).as_posix()]:
                    raise ValueError('Historical trajectory changed')
            cache[key] = trajectory(stem)
        item = aligned(cache[key],combined['h'][i])
        np.testing.assert_allclose(item['profile'][:,4],combined['momentum'][i,:,2]*1000.,atol=1.e-9)
        np.testing.assert_array_equal(item['seen'][-1],combined['obs'][i])
        np.testing.assert_allclose(item['impulses'][-1],combined['props'][i,2],rtol=0.,atol=1.e-8)
        items.append(item)
    return {k:np.asarray([r[k] for r in items]) for k in items[0]}


def records():
    archive = read(SOURCE.with_suffix('.json'))
    if digest(SOURCE)!=archive['windows']:
        raise ValueError('Changed V106 windows')
    with np.load(SOURCE,allow_pickle=False) as z:
        data = dict(z)
    expected = read(v108.ROOT/'scores/sources.json')
    cache = base.planner.load_models(v108.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    rows,files,timings = [],{},{}
    try:
        for family in v108.FAMILIES:
            for item in extension(v108.ROOT,family,cache,files):
                key = item['key']
                if key not in timings:
                    timings[key] = phases(v108.ROOT/'paired'/family/('full-'+key.split('/')[-1]))
                q = timings[key]
                h = item['h']
                rows.append(dict(**item,timing=q[len(q)-h+np.minimum(np.arange(4),h-1)]))
            print('V108',family,len(rows),flush=True)
    finally:
        cache['engine'].close()
    if len(files)!=216 or any(expected[k.split('/',1)[1]]!=v for k,v in files.items()):
        raise ValueError('Changed V108 recording')
    files.update(archive['files'])
    combined = {k:np.concatenate((v,np.asarray([r[k] for r in rows]))) for k,v in data.items()}
    combined.update(histories(combined,files))
    counts = {name:dict(layouts=len(set(combined['key'][mask])),
                        windows=[int((combined['h'][mask]>=j).sum()) for j in range(1,5)])
              for name,mask in masks(combined).items()}
    return combined,dict(prior=digest(SOURCE),files=files,counts=counts,
                         offsets_ms=(OFFSETS/.24).tolist())


def build(publish=False):
    dst,log = DIR/'windows.npz',DIR/'windows.json'
    if publish and (dst.exists() or log.exists()):
        raise FileExistsError(dst)
    data,meta = records()
    if publish:
        DIR.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dst,**data)
        save(log,dict(**meta,windows=digest(dst)))
    else:
        compare(dict(**meta,windows=digest(dst)),read(log),'V111 windows')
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
