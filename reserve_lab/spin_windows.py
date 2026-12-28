"""V115. Extend the historical archive with V112, reserving V116 for testing."""
from argparse import ArgumentParser

import numpy as np

from anchor_lab.spin_windows import phases
from bound_lab.windows import extension,base
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from rescue_lab import robot as v112
from rescue_lab.spin_windows import aligned,trajectory,OFFSETS


DIR = v112.ROOT.parent/'reserve'/'world'
SOURCE = v112.WORLD.parent/'windows.npz'


def masks(data):
    group = np.asarray([key.split('/')[0] for key in data['key']])
    allowed = ('terminal','stage','cycle','recovery','clearance','relay','fork','drive',
               'bound','budget','lateral','tandem','vector','anchor','rescue')
    if not np.isin(group,allowed).all():
        raise ValueError('Unknown source in V115 historical archive')
    tune = np.isin(group,('tandem','vector','anchor'))
    calibration = group=='rescue'
    return dict(fit=~(tune|calibration),tune=tune,calibration=calibration)


def records():
    archive = read(SOURCE.with_suffix('.json'))
    if digest(SOURCE)!=archive['windows']:
        raise ValueError('Changed V111 windows')
    with np.load(SOURCE,allow_pickle=False) as z:
        data = dict(z)
    expected = read(v112.ROOT/'scores/sources.json')
    cache = base.planner.load_models(v112.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    rows,files,timings,profiles = [],{},{},{}
    try:
        for family in v112.FAMILIES:
            for item in extension(v112.ROOT,family,cache,files):
                key = item['key']
                if key not in timings:
                    stem = v112.ROOT/'paired'/family/('full-'+key.split('/')[-1])
                    timings[key] = phases(stem)
                    profiles[key] = trajectory(stem)
                q = timings[key]
                h = item['h']
                extra = aligned(profiles[key],h)
                np.testing.assert_allclose(extra['profile'][:,4],item['momentum'][:,2]*1000.,atol=1.e-9)
                np.testing.assert_array_equal(extra['seen'][-1],item['obs'])
                np.testing.assert_allclose(extra['impulses'][-1],item['props'][2],rtol=0.,atol=1.e-8)
                rows.append(dict(**item,**extra,timing=q[len(q)-h+np.minimum(np.arange(4),h-1)]))
            print('V112',family,len(rows),flush=True)
    finally:
        cache['engine'].close()
    if len(files)!=216 or any(expected[k.split('/',1)[1]]!=v for k,v in files.items()):
        raise ValueError('Changed V112 recording')
    files.update(archive['files'])
    combined = {k:np.concatenate((v,np.asarray([r[k] for r in rows]))) for k,v in data.items()}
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
        compare(dict(**meta,windows=digest(dst)),read(log),'V115 windows')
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
