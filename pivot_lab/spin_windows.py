"""Build V135 supervision from measured angular momentum and RGB-D histories."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from descent_lab import spin_timing as timing
from finale_lab.spin import DIR as ORIGIN
from focus_lab import tail_windows as prior
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare

DIR = Path(__file__).resolve().parents[1]/'reference/pivot/world'
SOURCE = prior.DIR.parent
FIELDS = prior.prior.FIELDS
MODES = ('v128', 'full')


def masks(d):
    """Partition by release, grouping both controllers from a layout."""
    cohort = np.asarray([k.split('/')[0] for k in d['key']])
    tune = cohort=='descent'
    calibration = cohort=='focus'
    return dict(fit=~(tune|calibration),tune=tune,calibration=calibration)


def collect():
    logs = read(SOURCE/'rollout.json')['paired']
    hashes = read(SOURCE/'scores/sources.json')
    base = timing.base
    files, rows, scans = {}, [], {}
    cache = base.planner.load_models(base.robot.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    try:
        for mode in MODES:
            for case in logs[mode]['cases']:
                name, i = case['split'], case['case']
                folder = SOURCE/'paired'/name
                if name not in scans:
                    scans[name] = base._scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])[2]
                stem = folder/f'{mode}-{i:03d}'
                for ext in ('.npz','.json'):
                    path = stem.with_suffix(ext)
                    key = 'focus/'+path.relative_to(SOURCE).as_posix()
                    files[key] = digest(path)
                    if files[key]!=hashes[key[6:]]:
                        raise ValueError('Changed V132 recording')
                events,stream = timing.extract(stem)
                peaks = np.array([e['tilt_measured'] for e in events])
                if len(events)!=len(case['windows']):
                    raise ValueError('Missing physical records')
                for sample,win in zip(base.examples(stem,scans[name],cache),case['windows'],strict=True):
                    h = sample['h']
                    if h!=len(win['steps']) or win['push']+h-2!=len(events):
                        raise ValueError('Broken forecast clock')
                    past = timing.aligned(stream,h)
                    np.testing.assert_array_equal(past['seen'][-1],sample['obs'])
                    np.testing.assert_allclose(past['profile'][:,4],sample['momentum'][:,2]*1000.,atol=1.e-8)
                    rows.append(dict(**sample,**past,key=f'focus/{name}/{i:03d}',
                                     peak_tilt=peaks[len(events)-h+np.minimum(np.arange(4),h-1)]))
    finally:
        cache['engine'].close()
    return {k:np.array([r[k] for r in rows]) for k in (*FIELDS,'profile')},files


def join(data):
    if digest(prior.DIR/'calibration.npz')!=read(prior.DIR/'calibration.json')['archive']:
        raise ValueError('V131 archive changed')
    with np.load(prior.DIR/'calibration.npz',allow_pickle=False) as previous:
        old = prior.join(previous)
    return {k:np.concatenate((old[k],data[k])) for k in FIELDS}


def profiles(d, fresh, files):
    """V119 has saved labels. Resolve later trajectories against the exact prefix."""
    origin = ORIGIN/'windows.npz'
    files['finale/world/windows.npz'] = digest(origin)
    with np.load(origin,allow_pickle=False) as z:
        n = len(z['h'])
        for k in ('h','key','completed','commands'):
            np.testing.assert_array_equal(z[k],d[k][:n])
        values = list(z['profile'])
    cache = {}
    for j in range(n,len(d['key'])-len(fresh)):
        group,scene,i = d['key'][j].split('/')
        arms = ('v124','full') if group=='descent' else ('full',)
        h = d['h'][j]
        for arm in arms:
            name = f'{group}/paired/{scene}/{arm}-{i}'
            if name not in cache:
                stem = SOURCE.parent/name
                cache[name] = timing.extract(stem)[1]
                for ext in ('.npz','.json'):
                    files[name+ext] = digest(stem.with_suffix(ext))
            stream = cache[name]
            angle,u,obs,_ = stream
            if (len(u)-h==d['completed'][j] and np.array_equal(obs[-h-1],d['obs'][j])
                    and np.array_equal(u[-h:],d['commands'][j,:h])):
                values.append(timing.aligned(stream,h)['profile'])
                break
        else:
            raise ValueError(f'No recorded command match for {d["key"][j]}')
    return np.concatenate((np.asarray(values),fresh))


def build(publish=False):
    dest,meta = DIR/'calibration.npz',DIR/'calibration.json'
    if publish and (dest.exists() or meta.exists()):
        raise FileExistsError(dest)
    data,files = collect()
    d = join(data)
    data['profile'] = profiles(d,data['profile'],files)
    if data['profile'].shape!=(len(d['key']),4,9) or not np.isfinite(data['profile']).all():
        raise ValueError('Bad momentum supervision')
    counts = {tag:dict(layouts=len(set(d['key'][mask])),
                       windows=[int((d['h'][mask]>=j).sum()) for j in range(1,5)])
              for tag,mask in masks(d).items()}
    receipt = dict(parent=digest(prior.DIR/'calibration.npz'),files=files,counts=counts,
                   source=digest(SOURCE/'rollout.json'),arms=list(MODES))
    if publish:
        DIR.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest,**data)
        save(meta,dict(**receipt,archive=digest(dest)))
    else:
        compare(dict(**receipt,archive=digest(dest)),read(meta),'V135 archive')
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
