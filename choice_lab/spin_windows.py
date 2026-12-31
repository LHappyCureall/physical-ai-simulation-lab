"""V159. Rebuild V156 held-out windows and append them to the frozen V155 archive."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from steady_lab import spin_windows as prior
from descent_lab import spin_timing as timing
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read

DIR = Path(__file__).resolve().parents[1]/'reference/choice/world'
SOURCE = prior.DIR.parent
ARMS = ('v148', 'full')
FIELDS = prior.FIELDS


def masks(data):
    """Keep both arms and all suffixes from a layout together."""
    group = np.array([name.split('/')[0] for name in data['key']])
    return dict(fit=~np.isin(group, ['belief','steady']), tune=group=='belief', check=group=='steady')


def collect():
    audit = read(SOURCE/'rollout.json')['paired']
    original = read(SOURCE/'scores/sources.json')
    base = timing.base
    cache = base.planner.load_models(base.robot.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    inputs, scans, rows = {}, {}, []
    try:
        for arm in ARMS:
            cases = audit[arm]['cases']
            if sorted((c['split'],c['case']) for c in cases)!=[
                    (s,i) for s in ('east','high','low','west') for i in range(27)]:
                raise ValueError('Incomplete V156 panel')
            for case in cases:
                s,i = case['split'],case['case']
                folder = SOURCE/'paired'/s
                if s not in scans:
                    scans[s] = base._scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])[2]
                stem = folder/f'{arm}-{i:03d}'
                for ext in ('.json','.npz'):
                    path = stem.with_suffix(ext)
                    label = path.relative_to(SOURCE).as_posix()
                    inputs[label] = digest(path)
                    if inputs[label]!=original[label]:
                        raise ValueError(f'Changed V156 source {label}')
                events, history = timing.extract(stem)
                peaks = np.asarray([ev['tilt_measured'] for ev in events])
                if len(events)!=len(case['windows']):
                    raise ValueError('Missing exposure')
                for row,win in zip(base.examples(stem,scans[s],cache),case['windows'],strict=True):
                    h = row['h']
                    if h!=len(win['steps']) or win['push']+h!=len(events)+2:
                        raise ValueError('Inconsistent commands')
                    prefix = timing.aligned(history,h)
                    np.testing.assert_array_equal(prefix['seen'][-1],row['obs'])
                    np.testing.assert_allclose(prefix['profile'][:,4],row['momentum'][:,2]*1000.,atol=1.e-8)
                    rows.append(dict(**row,**prefix,key=f'steady/{s}/{i:03d}',
                                     peak_tilt=peaks[len(events)-h+np.minimum(np.arange(4),h-1)]))
    finally:
        cache['engine'].close()
    return {k:np.asarray([r[k] for r in rows]) for k in FIELDS},inputs


def checked(folder):
    path = folder/'calibration.npz'
    if digest(path)!=read(folder/'calibration.json')['archive']:
        raise ValueError(f'Changed archive {path}')
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in FIELDS}


def join(data):
    old = prior.join(checked(prior.DIR))
    return {k:np.concatenate((old[k],data[k])) for k in FIELDS}


def main(publish=False):
    path,meta = DIR/'calibration.npz',DIR/'calibration.json'
    if publish and (path.exists() or meta.exists()):
        raise FileExistsError(path)
    data,inputs = collect()
    d = join(data)
    counts = {name:dict(layouts=len(set(d['key'][m])),
                        windows=[int((d['h'][m]>=h).sum()) for h in range(1,5)])
              for name,m in masks(d).items()}
    info = dict(parent=digest(prior.DIR/'calibration.npz'),files=inputs,arms=list(ARMS),counts=counts,
                source=digest(SOURCE/'rollout.json'))
    if publish:
        DIR.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,**data)
        save(meta,dict(**info,archive=digest(path)))
    else:
        compare(dict(**info,archive=digest(path)),read(meta),'V156 windows')
        for k,v in checked(DIR).items():
            if v.dtype.kind=='f':
                np.testing.assert_allclose(data[k],v,rtol=0.,atol=1.e-8)
            else:
                np.testing.assert_array_equal(data[k],v)
    print(counts)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    main(**vars(cli.parse_args()))
