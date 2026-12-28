"""V119. Extend the historical archive with V116, reserving V120 for testing."""
from argparse import ArgumentParser

import numpy as np
from scipy.spatial.transform import Rotation

from anchor_lab.spin_windows import phases
from bound_lab.windows import extension,base
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from reserve_lab import robot as v116
from rescue_lab.spin_windows import aligned,trajectory,OFFSETS


DIR = v116.ROOT.parent/'finale'/'world'
SOURCE = v116.WORLD.parent/'windows.npz'


def masks(data):
    group = np.asarray([key.split('/')[0] for key in data['key']])
    allowed = ('terminal','stage','cycle','recovery','clearance','relay','fork','drive',
               'bound','budget','lateral','tandem','vector','anchor','rescue','reserve')
    if not np.isin(group,allowed).all():
        raise ValueError('Unknown source in V119 historical archive')
    tune = np.isin(group,('vector','anchor','rescue'))
    calibration = group=='reserve'
    return dict(fit=~(tune|calibration),tune=tune,calibration=calibration)


def profiles(stem):
    """Shared clock for all bodies, fixed origin at the target centre at peak speed."""
    p = read(stem.with_suffix('.json'))['properties']
    inertia = np.asarray(p['inertias_kg_m2']).reshape(3,3,3)
    masses = np.asarray(p['masses_kg'])
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        frames,t = z['state'].astype(float),z['ticks']
        if int(z['hz'])!=240 or t[0]!=0 or t[-1]+1!=len(frames) or np.any(np.diff(t)<=0):
            raise ValueError('Invalid measurement clock')
    def peak(a,b):
        return np.clip(a+np.linalg.norm(frames[a:b,0,10:13],axis=-1).argmax()+OFFSETS,a,b-1)
    sample = frames[np.asarray([peak(a,b) for a,b in zip(t,t[1:])])]
    R = Rotation.from_quat(sample[...,3:7].reshape(-1,4)).as_matrix().reshape(*sample.shape[:3],3,3)
    spin = (R@inertia@R.swapaxes(-1,-2)@sample[...,10:13,None])[...,0]
    r = sample[...,:3]-sample[:,4:5,0:1,:3]
    orbital = np.cross(r,sample[...,7:10]*masses[:,None]).sum(-2)
    angle = np.degrees(2.*np.arcsin(np.minimum(1.,np.linalg.norm(frames[...,3:5],axis=-1))))
    maxima = np.asarray([angle[a:b+1].max(0) for a,b in zip(t,t[1:])])
    return np.concatenate((spin,orbital[...,None,:]),axis=-2)*1000.,maxima


def measured(data,files):
    cache,labels,tilt = {},[],[]
    for key,h in zip(data['key'],data['h'],strict=True):
        group,split,number = key.split('/')
        if key not in cache:
            stem = v116.ROOT.parent/group/'paired'/split/f'full-{number}'
            for ext in ('.json','.npz'):
                p = stem.with_suffix(ext)
                if digest(p)!=files[p.relative_to(v116.ROOT.parent).as_posix()]:
                    raise ValueError('Source changed')
            cache[key] = profiles(stem)
        table,peaks = cache[key]
        ix = len(table)-h+np.minimum(np.arange(4),h-1)
        labels.append(table[ix])
        tilt.append(peaks[ix])
    angular = np.asarray(labels)
    np.testing.assert_allclose(angular[...,0,2],data['profile'],atol=1.e-8,rtol=0.)
    np.testing.assert_allclose(angular[:,:,4,0,:],1000.*data['momentum'],atol=1.e-8,rtol=0.)
    net = angular[...,2][:,:,[4,5,6,8]].sum(-1)
    np.testing.assert_allclose(np.diff(net,axis=-1),1000.*data['balance'][...,2],atol=1.e-8,rtol=0.)
    return angular,np.asarray(tilt)


def records():
    archive = read(SOURCE.with_suffix('.json'))
    if digest(SOURCE)!=archive['windows']:
        raise ValueError('Changed V115 windows')
    with np.load(SOURCE,allow_pickle=False) as z:
        data = dict(z)
    expected = read(v116.ROOT/'scores/sources.json')
    cache = base.planner.load_models(v116.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    rows,files,timings,profiles = [],{},{},{}
    try:
        for family in v116.FAMILIES:
            for item in extension(v116.ROOT,family,cache,files):
                key = item['key']
                if key not in timings:
                    stem = v116.ROOT/'paired'/family/('full-'+key.split('/')[-1])
                    timings[key] = phases(stem)
                    profiles[key] = trajectory(stem)
                q = timings[key]
                h = item['h']
                extra = aligned(profiles[key],h)
                np.testing.assert_allclose(extra['profile'][:,4],item['momentum'][:,2]*1000.,atol=1.e-9)
                np.testing.assert_array_equal(extra['seen'][-1],item['obs'])
                np.testing.assert_allclose(extra['impulses'][-1],item['props'][2],rtol=0.,atol=1.e-8)
                rows.append(dict(**item,**extra,timing=q[len(q)-h+np.minimum(np.arange(4),h-1)]))
            print('V116',family,len(rows),flush=True)
    finally:
        cache['engine'].close()
    if len(files)!=216 or any(expected[k.split('/',1)[1]]!=v for k,v in files.items()):
        raise ValueError('Changed V116 recording')
    files.update(archive['files'])
    combined = {k:np.concatenate((v,np.asarray([r[k] for r in rows]))) for k,v in data.items()}
    combined['angular'],combined['peak_tilt'] = measured(combined,files)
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
        compare(dict(**meta,windows=digest(dst)),read(log),'V119 windows')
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
