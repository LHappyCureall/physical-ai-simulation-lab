"""V102. Keep the complete V104 experiment out of training and calibration."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from bound_lab.windows import extension,base
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from tandem_lab import robot as v100
from tandem_lab.spin_windows import masks as old_masks


DIR = Path(__file__).resolve().parents[1]/'reference/vector/world'
SOURCE = v100.WORLD.parent/'windows.npz'


def masks(data):
    calibration = np.char.startswith(data['key'],'tandem/')
    old = old_masks(data)
    return dict(fit=old['fit'] & ~calibration,
                tune=(old['tune'] | old['calibration']) & ~calibration,
                calibration=calibration)


def records():
    if digest(SOURCE)!=read(SOURCE.with_suffix('.json'))['windows']:
        raise ValueError('Modified V98 windows')
    with np.load(SOURCE,allow_pickle=False) as z:
        data = dict(z)
    expected = read(v100.ROOT/'scores/sources.json')
    cache = base.planner.load_models(v100.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    rows,files = [],{}
    try:
        for family in v100.FAMILIES:
            rows.extend(extension(v100.ROOT,family,cache,files))
            print('V100',family,len(rows),flush=True)
    finally:
        cache['engine'].close()
    if len(files)!=216 or any(expected[k.split('/',1)[1]]!=v for k,v in files.items()):
        raise ValueError('Modified V100 recording')
    combined = {k:np.concatenate((v,np.asarray([r[k] for r in rows]))) for k,v in data.items()}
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
        compare(dict(**meta,windows=digest(dst)),read(log),'V102 windows')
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
