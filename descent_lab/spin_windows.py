"""V127. Rebuild V124 suffixes and freeze a temporal split by physical layout."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from finale_lab import spin as v119, spin_fit as fit, spin_timing
from guard_lab import spin_windows as parent
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare


DIR = Path(__file__).resolve().parents[1]/'reference/descent/world'
SOURCE = parent.DIR.parent
FIELDS = (*fit.INPUTS, *v119.PAST, 'actual','peak_tilt','h','key')


def masks(data):
    groups = np.array([name.split('/')[0] for name in data['key']])
    valid = ('terminal','stage','cycle','recovery','clearance','relay','fork','drive','bound',
             'budget','lateral','tandem','vector','anchor','rescue','reserve','finale','guard')
    if not np.isin(groups,valid).all():
        raise ValueError('Unexpected source in V127 archive')
    tune = np.isin(groups,('reserve','finale'))
    # Keep the first eight V124 starts in each family to update the dynamics.
    calib = np.array([g=='guard' and int(k.rsplit('/',1)[-1])>=8
                      for k,g in zip(data['key'],groups,strict=True)])
    return dict(fit=~(tune|calib),tune=tune,calibration=calib)


def records():
    cases = read(SOURCE/'rollout.json')['paired']['full']['cases']
    hashes = read(SOURCE/'scores/sources.json')
    files = {}
    for case in cases:
        for suffix in ('npz','json'):
            key = f"paired/{case['split']}/full-{case['case']:03d}.{suffix}"
            files[key] = digest(SOURCE/key)
            if hashes[key]!=files[key]:
                raise ValueError('Changed V124 archive source')
    samples,events = spin_timing.records(SOURCE,cases)
    for row in samples:
        i = row['index']
        c = cases[i]
        n = row['h']
        peak = np.array([a['tilt_measured'] for a in events[i]])
        row.update(key=f"guard/{c['split']}/{c['case']:03d}",
                   peak_tilt=peak[len(peak)-n+np.minimum(np.arange(4),n-1)])
    return {k:np.array([r[k] for r in samples]) for k in FIELDS},files


def join(data):
    if digest(v119.DIR/'windows.npz')!=read(v119.DIR/'windows.json')['windows']:
        raise ValueError('Changed V119 archive')
    if digest(parent.DIR/'calibration.npz')!=read(parent.DIR/'calibration.json')['archive']:
        raise ValueError('Changed V123 archive')
    with np.load(parent.DIR/'calibration.npz',allow_pickle=False) as z:
        previous = parent.join(z)
    return {k:np.concatenate((previous[k],data[k])) for k in FIELDS}


def build(publish=False):
    dest,meta = DIR/'calibration.npz',DIR/'calibration.json'
    if publish and (dest.exists() or meta.exists()):
        raise FileExistsError(dest)
    data,files = records()
    all_data = join(data)
    counts = {tag:dict(layouts=len(set(all_data['key'][mask])),
                       windows=[int((all_data['h'][mask]>=j).sum()) for j in range(1,5)])
              for tag,mask in masks(all_data).items()}
    receipt = dict(legacy=digest(v119.DIR/'windows.npz'),parent=digest(parent.DIR/'calibration.npz'),files=files,counts=counts,
                   source=digest(SOURCE/'rollout.json'))
    if publish:
        DIR.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest,**data)
        save(meta,dict(**receipt,archive=digest(dest)))
    else:
        compare(dict(**receipt,archive=digest(dest)),read(meta),'V127 historical archive')
        with np.load(dest,allow_pickle=False) as z:
            for k,v in data.items():
                if v.dtype.kind=='f':
                    np.testing.assert_allclose(v,z[k],atol=1.e-8,rtol=0.)
                else:
                    np.testing.assert_array_equal(v,z[k])
    print(counts)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    build(**vars(cli.parse_args()))
