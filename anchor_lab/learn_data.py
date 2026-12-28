"""Historical action replay, V104 proposal support and paired executions through V105."""
import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from vector_lab import learn_data as archived,robot as v104
from vector_lab.learn_data import (SPLITS,REFERENCE,branches,load,observation,partition,sample)
from . import learn


def panel(inputs):
    rows,contexts,support = [],{},[]
    root = v104.ROOT
    hashes = read(root/'scores/sources.json')
    for s in SPLITS:
        folder = root/'paired'/s
        scan = folder/'scan.npz'
        sha = digest(scan)
        if sha!=hashes[scan.relative_to(root).as_posix()]:
            raise ValueError('Unexpected V104 scan')
        inputs[scan.relative_to(REFERENCE).as_posix()] = sha
        with np.load(scan,allow_pickle=False) as z:
            tiles = tuple(z[f'cells_{i}'] for i in range(3))
        for i in range(27):
            key = (root.name,s,i)
            for mode in ('v46','full'):
                log,z = load(folder/f'{mode}-{i:03d}',inputs,root,hashes)
                if (log['split'],log['case'],log['mode'])!=(s,i,mode):
                    raise ValueError('Mislabeled V104 action')
                if len(z['actions'])<2 and mode=='v46':
                    continue
                plan = log['plans'][1]
                source = observation(z,plan,tiles)
                if mode=='full':
                    contexts[key] = source
                    h = plan['horizon']
                    if h['vector']['mode']!='full' or not h['vector']['generated']:
                        raise ValueError('Expected V104 post-probe proposals')
                    features = learn.features(source[1],z['observed'][0],z['goal'],source[2],
                                              plan['estimated_friction'])
                    support.append((key,features,any(f['feasible'] and f['generated'] for f in h['finalists'])))
                if len(z['actions'])>=2:
                    rows.append(sample(key,'v104',source,log,z))
    if len(support)!=108 or sum(r[2] for r in support)!=75:
        raise ValueError('V104 proposal labels do not match the audited panel')
    return rows,contexts,support


def build():
    rows,pairs,inputs = archived.build()
    if inputs!=read(v104.MODEL.parent/'training.json')['inputs']:
        raise ValueError('Changed historical replay')
    data,contexts,support = panel(inputs)
    restarts = branches(inputs,contexts,v104.ROOT/'forks',v104.ROOT,'check104',3)
    restarts += branches(inputs,contexts,learn.DEST.parent/'explore',v104.ROOT,'v105',6)
    if (len({a.layout for a,b in restarts})!=len(restarts)
            or any(partition(a.layout[2])!='fit' for a,b in restarts if a.group=='v105')):
        raise ValueError('Duplicate or nontraining V105 layout')
    return rows+data+[r for ab in restarts for r in ab],pairs+restarts,support,inputs
