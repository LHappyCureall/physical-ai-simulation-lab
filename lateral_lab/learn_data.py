"""V93 and V96 labels from verified executed strokes. Keep all related resets together."""
from pathlib import Path

import numpy as np

from budget_lab.train import returns
from object_lab.observations import digest
from pose_lab.audit import read
from relay_lab import robot as relay
from relay_lab.train import Example,HISTORY,partition,batch
from . import learn


def row(log,z,j,*,obs=None):
    plan = log['plans'][j]
    h = plan['horizon']
    f = h['finalists'][h['selected']]
    if not f['feasible']:
        raise ValueError('Infeasible training action')
    np.testing.assert_allclose(z['actions'][j],f['commands'][0],rtol=0.,atol=1.e-8)
    x = learn.features([f],z['observed'][j] if obs is None else obs,z['observed'][0],
                       z['goal'],5-j,plan['estimated_friction'],plan['estimated_mass'])[0]
    return x,f.get('base_cost_m',f['cost_m'])


def targets(z):
    reward,_,_ = returns(z['state'],z['ticks'],z['goal'])
    if len(reward)!=len(z['actions']) or len(reward)>5:
        raise ValueError('Bad action count')
    _,across = learn.frame(z['state'][0],z['goal'])
    lateral = (z['state'][z['ticks'][1:],0,:2]-z['goal'])@across
    return np.column_stack([abs(lateral)*1000./learn.SCALE_MM,reward])


def build():
    examples,twins,sources = [],{},{}
    def trial(stem,layout,group,base,expected,*,resume=False,origin=None):
        key = stem.relative_to(relay.ROOT.parent).as_posix()
        files = [stem.with_suffix(ext) for ext in ('.npz','.json')]
        hashes = [digest(p) for p in files]
        if any(expected[p.relative_to(base).as_posix()]!=sha for p,sha in zip(files,hashes,strict=True)):
            raise ValueError('Archive changed '+key)
        sources[key] = hashes
        log = read(files[1])
        with np.load(files[0],allow_pickle=False) as data:
            z = {k:data[k] for k in ('ticks','goal','state','observed','actions')}
        y = targets(z)
        start = log['fork_index'] if origin is not None or resume else 0
        for j in range(max(2,start+int(resume)),len(y)):
            intervene = origin is not None and j==start
            obs = None
            if intervene:
                _,s,i = layout
                with np.load(origin.ROOT/f'paired/{s}/full-{i:03d}.npz',allow_pickle=False) as src:
                    obs = src['observed'][j]
            x,cost = row(log,z,j,obs=obs)
            ex = Example(group,layout,j,x,y[j],cost)
            examples.append(ex)
            if intervene:
                policy = log['mode'] in ('updated','seed')
                fork = twins.setdefault((layout,j,policy),{})
                if log['mode'] in fork:
                    raise ValueError('Duplicate branch')
                fork[log['mode']] = ex

    for cohort in (*HISTORY,relay.v84,relay.v88,relay):
        base = cohort.ROOT
        expected = read(base/'scores/sources.json')
        for split in relay.FAMILIES:
            for i in range(27):
                for mode in ('v46','full'):
                    stem = base/f'paired/{split}/{mode}-{i:03d}'
                    trial(stem,(base.name,split,i),'v92' if cohort is relay else
                          'v88' if cohort is relay.v88 else 'old',base,expected)
    for base,report,origin,group in [
            (relay.v88.ROOT/'branches','scores',relay.v84,'v87fork'),
            (relay.v88.ROOT/'resume','results',relay.v88,'v88resume'),
            (relay.ROOT/'forks','results',relay,'v92fork')]:
        expected = read(base/(report+'.json'))['files' if group=='v92fork' else 'sources']
        for name in sorted(expected):
            path = Path(name)
            if path.suffix!='.json' or '-' not in path.stem:
                continue
            i = int(path.stem.split('-')[-1])
            resume = group=='v88resume'
            trial(base/path.with_suffix(''),(origin.ROOT.name,path.parent.name,i),
                  group,base,expected,resume=resume,origin=None if resume else origin)
    pairs = [(arms['updated'],arms['seed']) if policy else (arms['factual'],arms['alternative'])
             for (_,_,policy),arms in twins.items()]
    if not pairs or any(a.layout!=b.layout or a.stroke!=b.stroke or a.stroke<2 for a,b in pairs):
        raise ValueError('Missing aligned comparison')
    return examples,pairs,sources
