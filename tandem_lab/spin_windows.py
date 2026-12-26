"""V98. Use complete measured angular impulse histories through V96."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from bound_lab.windows import extension,base
from lateral_lab import robot as v96
from lateral_lab.spin_windows import FIELDS,masks as historical
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare


DIR = Path(__file__).resolve().parents[1]/'reference/tandem/world'
SOURCE = v96.FROZEN.parent/'windows.npz'


def masks(data):
    calib = np.char.startswith(data['key'],'lateral/')
    old = historical(data)
    return dict(fit=old['fit'] & ~calib,tune=(old['tune'] | old['calibration']) & ~calib,
                calibration=calib)


def records():
    if digest(SOURCE)!=read(SOURCE.with_suffix('.json'))['windows']:
        raise ValueError('Modified V90 source')
    with np.load(SOURCE,allow_pickle=False) as z:
        data = {k:z[k] for k in FIELDS+('balance','momentum')}
    cache = base.planner.load_models(v96.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    rows,files = [],{}
    try:
        for name in ('relay','lateral'):
            folder = v96.ROOT.parent/name
            expected = read(folder/'scores/sources.json')
            found = {}
            for family in v96.FAMILIES:
                rows.extend(extension(folder,family,cache,found))
                print(name,family,len(rows),flush=True)
            if len(found)!=216 or any(expected[k.split('/',1)[1]]!=v for k,v in found.items()):
                raise ValueError('Historical trajectories changed')
            files.update(found)
    finally:
        cache['engine'].close()
    data = {k:np.concatenate((v,np.asarray([r[k] for r in rows]))) for k,v in data.items()}
    groups = masks(data)
    counts = {name:dict(layouts=len(set(data['key'][mask])),
                        windows=[int((data['h'][mask]>=k).sum()) for k in range(1,5)])
              for name,mask in groups.items()}
    return data,dict(prior=digest(SOURCE),files=files,counts=counts)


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
        compare(dict(**meta,windows=digest(dst)),read(log),'V98 windows')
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
