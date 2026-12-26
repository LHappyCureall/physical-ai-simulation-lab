"""V90. Keep the complete V88 study out of fitting and selection."""
from argparse import ArgumentParser
import numpy as np
from recovery_lab import robot as previous
from recovery_lab.windows import INPUTS, OUTPUTS, HISTORY as PAST, extension, base
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare


DIR = previous.ROOT.parent/'relay'/'world'
HISTORY = (*PAST,'recovery')


def records():
    folder = previous.WORLD.parent
    manifest = read(folder/'windows.json')
    path = folder/'windows.npz'
    if digest(path) != manifest['windows']:
        raise ValueError('V86 training windows have changed')
    with np.load(path,allow_pickle=False) as z:
        src = dict(z)
    hashes = manifest['files'].copy()
    for name,sha in hashes.items():
        if digest(previous.ROOT.parent/name) != sha:
            raise ValueError(f'Historical source changed: {name}')
    cache = base.planner.load_models(previous.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    rows = []
    try:
        for split in previous.FAMILIES:
            rows.extend(extension(previous.ROOT,split,cache,hashes))
            print('V88',split,len(rows),flush=True)
    finally:
        cache['engine'].close()
    for r in rows:
        r['train'] = False
    result = {k:np.concatenate((v,np.asarray([r[k] for r in rows])),axis=0) for k,v in src.items()}
    hold = np.char.startswith(result['key'],'recovery/')
    result['calibration'] = ~result['train'] & ~hold
    counts = {}
    for group,mask in [('train',result['train']),('calibration',result['calibration']),('hold',hold)]:
        counts[group] = dict(layouts=len(set(result['key'][mask])),
                             windows=[int((result['h'][mask]>=j).sum()) for j in range(1,5)])
    return result,dict(files=hashes,prior=manifest['windows'],counts=counts)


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
        compare(dict(**meta,windows=digest(dst)),read(path),'V90 windows')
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
