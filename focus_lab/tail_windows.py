"""V131 development records, keeping the two V128 arms in one partition."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from descent_lab import spin_timing as timing, spin_windows as prior
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
DIR = Path(__file__).resolve().parents[1]/'reference/focus/world'

SOURCE = prior.DIR.parent


def masks(data):
    groups = np.array([key.split('/')[0] for key in data['key']])
    tune = np.isin(groups, ('finale','guard'))
    calib = groups=='descent'
    return dict(fit=~(tune|calib), tune=tune, calibration=calib)


def records():
    panels = read(SOURCE/'rollout.json')['paired']
    hashes = read(SOURCE/'scores/sources.json')
    files, rows = {}, []
    base = timing.base
    cache = base.planner.load_models(base.robot.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(), engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    layouts = {}
    try:
        for mode in ('v124','full'):
            for case in panels[mode]['cases']:
                name = case['split']
                folder = SOURCE/'paired'/name
                if name not in layouts:
                    meta = read(folder/'manifest.json')
                    layouts[name] = base._scan(folder/'scan.npz',meta['scan_sha256'])[2]
                stem = folder/f"{mode}-{case['case']:03d}"
                for ext in ('.npz','.json'):
                    path = stem.with_suffix(ext)
                    key = path.relative_to(SOURCE).as_posix()
                    files[key] = digest(path)
                    if files[key] != hashes[key]:
                        raise ValueError('V128 recording changed')
                events,stream = timing.extract(stem)
                peaks = np.array([e['tilt_measured'] for e in events])
                if len(events) != len(case['windows']):
                    raise ValueError('Unexpected number of forecast windows')
                for sample,win in zip(base.examples(stem,layouts[name],cache),case['windows'],strict=True):
                    h = sample['h']
                    if h != len(win['steps']) or win['push']+h-2 != len(events):
                        raise ValueError('Incorrect horizon')
                    prefix = timing.aligned(stream,h)
                    np.testing.assert_array_equal(prefix['seen'][-1],sample['obs'])
                    np.testing.assert_allclose(prefix['impulses'][-1],sample['props'][2],atol=1.e-9)
                    rows.append(dict(**sample,**prefix,key=f"descent/{name}/{case['case']:03d}",
                                     peak_tilt=peaks[len(events)-h+np.minimum(np.arange(4),h-1)]))
    finally:
        cache['engine'].close()
    return {k:np.array([r[k] for r in rows]) for k in prior.FIELDS},files


def join(data):
    path = prior.DIR/'calibration.npz'
    if digest(path) != read(prior.DIR/'calibration.json')['archive']:
        raise ValueError('V127 archive changed')
    with np.load(path,allow_pickle=False) as old:
        previous = prior.join(old)
    return {k:np.concatenate((previous[k],data[k])) for k in prior.FIELDS}


def build(publish=False):
    dest,meta = DIR/'calibration.npz',DIR/'calibration.json'
    if publish and (dest.exists() or meta.exists()):
        raise FileExistsError(dest)
    data,files = records()
    all_data = join(data)
    counts = {tag:dict(layouts=len(set(all_data['key'][mask])),
                       windows=[int((all_data['h'][mask]>=j).sum()) for j in range(1,5)])
              for tag,mask in masks(all_data).items()}
    receipt = dict(parent=digest(prior.DIR/'calibration.npz'),files=files,counts=counts,
                   source=digest(SOURCE/'rollout.json'),arms=['v124','full'])
    if publish:
        DIR.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest,**data)
        save(meta,dict(**receipt,archive=digest(dest)))
    else:
        compare(dict(**receipt,archive=digest(dest)),read(meta),'V131 calibration archive')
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
