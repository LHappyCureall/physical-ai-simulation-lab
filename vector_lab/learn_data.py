"""Construct post-probe examples without using later observations as proposal inputs."""
from dataclasses import dataclass

import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from reach_lab import contact
from tandem_lab import robot as v100
from tandem_lab.learn_data import (HISTORY,REFERENCE,SPLITS,load,partition,targets,v96)
from . import learn

FORK = learn.DEST.parent/'explore'


@dataclass
class Sample:
    layout: tuple
    group: str
    x: np.ndarray
    action: np.ndarray
    reward: float
    passed: bool


def observation(z,plan,tiles):
    obs = z['observed'][1]
    geometry = contact.frame(obs,tiles)
    ctx = learn.context(obs,z['observed'][0],z['goal'],geometry,plan['estimated_friction'])
    return ctx,obs,geometry


def sample(key,group,source,log,z):
    plan = log['plans'][1]
    h = plan['horizon']
    f = h['finalists'][h['selected']]
    if not f['feasible'] or f['commands']!=plan['commands']:
        raise ValueError('Missing or infeasible first command')
    np.testing.assert_allclose(z['actions'][1],f['commands'][0],rtol=0.,atol=1.e-8)
    y = learn.encode(*source,z['actions'][1:2],[f['body']])[0]
    ok,_,_,_,reward = targets(z)
    return Sample(key,group,source[0][0],y,float(reward),bool(ok))


def history(inputs):
    rows,contexts = [],{}
    for cohort in (*HISTORY,v96.v84,v96.v88,v96.v92,v96,v100):
        root = cohort.ROOT
        expected = read(root/'scores/sources.json')
        for s in SPLITS:
            folder = root/'paired'/s
            scan = folder/'scan.npz'
            sha = digest(scan)
            if sha!=expected[scan.relative_to(root).as_posix()]:
                raise ValueError('Changed source scan')
            inputs[scan.relative_to(REFERENCE).as_posix()] = sha
            with np.load(scan,allow_pickle=False) as z:
                tiles = tuple(z[f'cells_{i}'] for i in range(3))
            for i in range(27):
                key = (root.name,s,i)
                for mode in ('v46','full'):
                    log,z = load(folder/f'{mode}-{i:03d}',inputs,root,expected)
                    if (log['split'],log['case'],log['mode'])!=(s,i,mode):
                        raise ValueError('Mislabeled source')
                    if len(z['actions'])<2:
                        continue
                    source = observation(z,log['plans'][1],tiles)
                    if mode=='full' and cohort in (v96,v100):
                        contexts[key] = source
                    rows.append(sample(key,'v100' if cohort is v100 else 'historical',source,log,z))
    return rows,contexts


def branches(inputs,contexts,root,origin,group,count):
    pairs = []
    expected = read(root/'results.json')['files']
    for s in SPLITS:
        folder = root/s
        if (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists():
            raise ValueError('Missing exploration captures')
        schedule = read(folder/'schedule.json')
        manifest = read(folder/'manifest.json')
        for filename in ('manifest.json','schedule.json'):
            path = folder/filename
            sha = digest(path)
            if sha!=expected[s+'/'+filename]:
                raise ValueError('Changed exploration schedule')
            inputs[path.relative_to(REFERENCE).as_posix()] = sha
        cases = schedule['cases']
        recordings = [f"{m}-{c['case']:03d}" for c in cases for m in c['order']]
        if (schedule['split']!=s or any(manifest[k]!=v for k,v in schedule.items()) or
                manifest['recordings']!=recordings or len(cases)!=count or
                len({c['case'] for c in cases})!=count):
            raise ValueError('Unexpected exploration panel')
        for c in cases:
            i = c['case']
            key = (origin.name,s,i)
            stem = origin/f'paired/{s}/full-{i:03d}'
            if (c['fork_index']!=1 or sorted(c['order'])!=['alternative','factual'] or
                    inputs[stem.relative_to(REFERENCE).as_posix()]!=[c['hashes'][k] for k in ('npz','json')]):
                raise ValueError('Wrong parent command')
            parent = read(stem.with_suffix('.json'))['plans'][1]['horizon']
            if c['selected']!=parent['selected']:
                raise ValueError('Archived choice changed')
            arms = []
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                goal,probe = z['goal'],z['actions'][0]
            for m,index in (('factual',c['selected']),('alternative',c['alternative'])):
                log,z = load(folder/f'{m}-{i:03d}',inputs,root,expected)
                h = log['plans'][1]['horizon']
                if ((log['split'],log['case'],log['mode'],log['fork_index'])!=(s,i,m,1)
                        or h['selected']!=index or h['finalists']!=parent['finalists']):
                    raise ValueError('Wrong replayed choice')
                np.testing.assert_array_equal(goal,z['goal'])
                np.testing.assert_array_equal(probe,z['actions'][0])
                if arms:
                    np.testing.assert_array_equal(start,z['state'][z['ticks'][1]])
                start = z['state'][z['ticks'][1]]
                arms.append(sample(key,group,contexts[key],log,z))
            if np.array_equal(arms[0].action,arms[1].action):
                raise ValueError('Identical branch commands')
            pairs.append(tuple(arms))
    return pairs


def build():
    inputs = {}
    rows,contexts = history(inputs)
    pairs = branches(inputs,contexts,v100.ROOT/'explore',v96.ROOT,'v97',8)
    pairs += branches(inputs,contexts,v100.ROOT/'forks',v100.ROOT,'forks',3)
    pairs += branches(inputs,contexts,FORK,v100.ROOT,'v101',6)
    if len({a.layout for a,_ in pairs})!=len(pairs):
        raise ValueError('Repeated branch layout')
    if any(partition(a.layout[2])!='fit' for a,_ in pairs if a.group!='forks'):
        raise ValueError('Retention leakage')
    return rows+[a for pair in pairs for a in pair],pairs,inputs
