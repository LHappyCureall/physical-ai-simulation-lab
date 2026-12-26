"""V95 training windows, with per-layout separation of fit, tuning and calibration."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from relay_lab import robot as v92
from stage_lab import windows as base


DIR = Path(__file__).resolve().parents[1]/'reference/lateral/world'
FIELDS = ('obs','commands','guide','props','tiles','count','actual','h','key')
SOURCE = v92.WORLD.parent/'windows.npz'


def masks(z):
    history = np.char.startswith(z['key'],'recovery/') | np.char.startswith(z['key'],'relay/')
    tail = np.array([int(k.split('/')[-1]) for k in z['key']])
    # V90 used data through V84, so its held-out V88 and later V92 are the
    # only suitable sources for a calibration sample outside all prior fits.
    calibration = history & (tail>=15)
    tune = (~history) & (tail>=np.where(np.char.startswith(z['key'],'terminal/'),46,22))
    return dict(fit=~(calibration | tune),tune=tune,calibration=calibration)


def records():
    if digest(SOURCE)!=read(SOURCE.with_suffix('.json'))['windows']:
        raise ValueError('Modified historical windows')
    with np.load(SOURCE,allow_pickle=False) as z:
        src = {k:z[k] for k in FIELDS}
    hashes = read(v92.ROOT/'scores/sources.json')
    cache = base.planner.load_models(v92.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    rows,files = [],{}
    try:
        for split in v92.FAMILIES:
            folder = v92.ROOT/'paired'/split
            meta = read(folder/'manifest.json')
            layout = base._scan(folder/'scan.npz',meta['scan_sha256'])[2]
            for i in range(27):
                stem = folder/f'full-{i:03d}'
                for ext in ('.json','.npz'):
                    path = stem.with_suffix(ext)
                    key = path.relative_to(v92.ROOT).as_posix()
                    if digest(path)!=hashes[key]:
                        raise ValueError('Changed V92 recording')
                    files[key] = hashes[key]
                rows.extend(dict(**r,key=f'relay/{split}/{i:03d}') for r in base.examples(stem,layout,cache))
            print('V92',split,len(rows),flush=True)
    finally:
        cache['engine'].close()
    data = {k:np.concatenate((v,np.asarray([r[k] for r in rows]))) for k,v in src.items()}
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
        compare(dict(**meta,windows=digest(dst)),read(log),'V95 windows')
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
