"""V106. Keep the complete V108 experiment out of training and calibration."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from bound_lab.windows import extension,base
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from vector_lab import robot as v104
from vector_lab.spin_windows import masks as old_masks


DIR = Path(__file__).resolve().parents[1]/'reference/anchor/world'
SOURCE = v104.WORLD.parent/'windows.npz'


def masks(data):
    calibration = np.char.startswith(data['key'],'vector/')
    old = old_masks(data)
    return dict(fit=old['fit'] & ~calibration,
                tune=(old['tune'] | old['calibration']) & ~calibration,
                calibration=calibration)


PHASES = np.array([.45,.55,.65,.75,.85,1.,1.2])


def phases(stem):
    """Measure signed angular momentum integrals and first target-neighbor contact."""
    inertia = np.asarray(read(stem.with_suffix('.json'))['properties']['inertias_kg_m2'][0]).reshape(3,3)
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        hz = int(z['hz'])
        frames,t,c,phase = z['state'][:,0].astype(float),z['ticks'],z['contact'],z['phase']
    if hz!=240 or t[-1]!=len(frames)-1 or len(c)!=t[-1] or t[0]!=0 or np.any(np.diff(t)<=0):
        raise ValueError('Unexpected physics clock')
    R = Rotation.from_quat(frames[1:,3:7]).as_matrix()
    spin = (R@inertia@R.swapaxes(-1,-2)@frames[1:,10:13,None])[:,2,0]
    labels = []
    for a,b in zip(t[:-1],t[1:],strict=True):
        moving = np.flatnonzero(phase[a:b]==2)
        if not len(moving) or moving[-1]-moving[0]+1!=len(moving):
            raise ValueError('Invalid stroke phase')
        clock = (np.arange(b-a)-moving[0])/len(moving)
        hit = np.flatnonzero((c[a:b,0,1:]>1.e-7).any(-1))
        onset = clock[hit[0]] if len(hit) else 0.
        # The right-endpoint angular velocity belongs to the preceding physics tick.
        area = np.bincount(np.searchsorted(PHASES,clock,side='right'),
                           weights=spin[a:b]/hz,minlength=len(PHASES)+1)
        np.testing.assert_allclose(area.sum(),spin[a:b].sum()/hz,atol=1.e-12,rtol=0.)
        labels.append(np.r_[float(len(hit)>0),onset,len(moving)/hz,area])
    return np.asarray(labels)


def clocks(data,parts):
    cache,logs = {},{}
    samples = []
    for key,h in zip(data['key'],data['h'],strict=True):
        group,split,i = key.split('/')
        folder = v104.ROOT.parent/group
        if group not in logs:
            logs[group] = read(folder/'scores/sources.json')
        if key not in cache:
            stem = folder/'paired'/split/('full-'+i)
            for ext in ('.json','.npz'):
                path = stem.with_suffix(ext)
                value = digest(path)
                if logs[group][path.relative_to(folder).as_posix()]!=value:
                    raise ValueError('Historical contact labels changed')
                parts[path.relative_to(folder.parent).as_posix()] = value
            cache[key] = phases(stem)
        q = cache[key]
        if not 1<=h<len(q):
            raise ValueError('Misaligned temporal labels')
        samples.append(q[len(q)-h+np.minimum(np.arange(4),h-1)])
    return np.asarray(samples)


def records():
    if digest(SOURCE)!=read(SOURCE.with_suffix('.json'))['windows']:
        raise ValueError('Modified V102 windows')
    with np.load(SOURCE,allow_pickle=False) as z:
        data = dict(z)
    expected = read(v104.ROOT/'scores/sources.json')
    cache = base.planner.load_models(v104.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    rows,files = [],{}
    try:
        for family in v104.FAMILIES:
            rows.extend(extension(v104.ROOT,family,cache,files))
            print('V104',family,len(rows),flush=True)
    finally:
        cache['engine'].close()
    if len(files)!=216 or any(expected[k.split('/',1)[1]]!=v for k,v in files.items()):
        raise ValueError('Modified V104 recording')
    combined = {k:np.concatenate((v,np.asarray([r[k] for r in rows]))) for k,v in data.items()}
    combined['timing'] = clocks(combined,files)
    counts = {name:dict(layouts=len(set(combined['key'][mask])),
                        windows=[int((combined['h'][mask]>=k).sum()) for k in range(1,5)])
              for name,mask in masks(combined).items()}
    return combined,dict(prior=digest(SOURCE),files=files,counts=counts)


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
        compare(dict(**meta,windows=digest(dst)),read(log),'V106 windows')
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
