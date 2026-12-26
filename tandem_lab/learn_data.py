"""Verified second-push observations and terminal labels through V96 and V97 restarts."""
import numpy as np

from budget_lab.train import returns,GAMMA
from lateral_lab import robot as v96
from lateral_lab.learn import frame
from object_lab.observations import digest
from pose_lab.audit import read
from relay_lab.train import Example,HISTORY,partition,batch
from . import learn


SPLITS = v96.FAMILIES
REFERENCE = v96.ROOT.parent
FORK = learn.DEST.parent/'explore'
PENALTIES = np.array([.08,.10,.08])


def targets(z):
    """True terminal geometry and discounted return at the start of push two."""
    state,ticks,goal = (z[k] for k in ('state','ticks','goal'))
    reward,ok,_ = returns(state,ticks,goal)
    n = len(reward)
    if not 2<=n<=5 or n!=len(z['actions']):
        raise ValueError('Require an executed second command')
    along,across = frame(state[0],goal)
    end = state[-1,0,:2].astype(float)-goal
    others = state[:,1:,:2].astype(float)
    drift = np.linalg.norm(others-others[0],axis=-1).max()
    mm = 1000.*np.array([abs(end@along),abs(end@across),drift])
    value = reward[1]-GAMMA**(n-2)*(PENALTIES@np.minimum(mm/20.,2.))
    return np.array([float(ok),*mm,value])


def example(log,z,group,layout,*,obs=None):
    plan = log['plans'][1]
    h = plan['horizon']
    f = h['finalists'][h['selected']]
    if not f['feasible']:
        raise ValueError('Infeasible second command')
    np.testing.assert_allclose(z['actions'][1],f['commands'][0],rtol=0.,atol=1.e-8)
    inputs = learn.features([f],z['observed'][1] if obs is None else obs,z['observed'][0],
                            z['goal'],4,plan['estimated_friction'],plan['estimated_mass'])[0]
    return Example(group,layout,1,inputs,targets(z)/learn.SCALE,f.get('base_cost_m',f['cost_m']))


def load(stem,inputs,base,expected=None):
    paths = [stem.with_suffix(ext) for ext in ('.npz','.json')]
    hashes = [digest(p) for p in paths]
    if expected is not None and any(expected[p.relative_to(base).as_posix()]!=sha
                                    for p,sha in zip(paths,hashes,strict=True)):
        raise ValueError('Changed recording '+stem.name)
    inputs[stem.relative_to(REFERENCE).as_posix()] = hashes
    log = read(paths[1])
    with np.load(paths[0],allow_pickle=False) as data:
        z = {k:data[k] for k in ('ticks','goal','state','observed','actions')}
    if len(z['actions'])!=len(log['actions']) or len(z['actions'])>5:
        raise ValueError('Wrong action count')
    return log,z


def history():
    items,inputs = [],{}
    for cohort in (*HISTORY,v96.v84,v96.v88,v96.v92,v96):
        base = cohort.ROOT
        expected = read(base/'scores/sources.json')
        group = 'old' if cohort in HISTORY or cohort is v96.v84 else 'v96' if cohort is v96 else 'recent'
        for s in SPLITS:
            for i in range(27):
                for mode in ('v46','full'):
                    log,z = load(base/f'paired/{s}/{mode}-{i:03d}',inputs,base,expected)
                    if (log['split'],log['case'],log['mode'])!=(s,i,mode):
                        raise ValueError('Mislabeled source rollout')
                    if len(z['actions'])>=2:
                        items.append(example(log,z,group,(base.name,s,i)))
    return items,inputs


def branches(inputs,*,new):
    base = FORK if new else v96.v92.ROOT/'forks'
    source = v96.ROOT if new else v96.v92.ROOT
    group = 'v97' if new else 'v92fork'
    # Capture hashes immediately. On reconstruction also cross-check the
    # independently published restart audit when it has become available.
    expected = None if new and not (base/'results.json').exists() else read(base/'results.json')['files']
    pairs = []
    for s in SPLITS:
        folder = base/s
        if (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists():
            raise ValueError('Incomplete fork panel')
        meta = read(folder/'manifest.json')
        schedule = read(folder/'schedule.json')
        names = [f"{mode}-{r['case']:03d}" for r in schedule['cases'] for mode in r['order']]
        if (schedule['split']!=s or meta['recordings']!=names or
                any(meta[k]!=v for k,v in schedule.items())):
            raise ValueError('Fork manifest and schedule disagree')
        designs = [r for r in schedule['cases'] if r['fork_index']==1]
        if new and (len(designs)!=8 or len({r['case'] for r in designs})!=8 or
                    any(partition(r['case'])!='fit' for r in designs)):
            raise ValueError('Require eight distinct training layouts per family')
        for spec in designs:
            i = spec['case']
            stem = source/f'paired/{s}/full-{i:03d}'
            if inputs[stem.relative_to(REFERENCE).as_posix()]!=[spec['hashes'][e] for e in ('npz','json')]:
                raise ValueError('Source hashes changed')
            orig = read(stem.with_suffix('.json'))
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
                observed,goal,first = data['observed'][1],data['goal'],data['actions'][0]
            pool = orig['plans'][1]['horizon']['finalists']
            if orig['plans'][1]['horizon']['selected']!=spec['selected']:
                raise ValueError('Original choice changed')
            pair = []
            for mode,idx in (('factual',spec['selected']),('alternative',spec['alternative'])):
                log,z = load(folder/f'{mode}-{i:03d}',inputs,base,expected)
                if ((log['split'],log['case'],log['mode'],log['fork_index'])!=(s,i,mode,1) or
                        log['plans'][1]['horizon']['selected']!=idx or
                        log['plans'][1]['horizon']['finalists']!=pool):
                    raise ValueError('Unexpected forced decision')
                np.testing.assert_array_equal(goal,z['goal'])
                np.testing.assert_array_equal(first,z['actions'][0])
                if pair:
                    np.testing.assert_array_equal(start,z['state'][z['ticks'][1]])
                start = z['state'][z['ticks'][1]]
                pair.append(example(log,z,group,(source.name,s,i),obs=observed))
            if pool[spec['selected']]['commands'][0]==pool[spec['alternative']]['commands'][0]:
                raise ValueError('Identical branch actions')
            pairs.append(tuple(pair))
    return pairs


def build():
    items,inputs = history()
    raw_pairs = branches(inputs,new=False)+branches(inputs,new=True)
    items.extend(r for ab in raw_pairs for r in ab)
    pairs = [(a,b) for a,b in raw_pairs if partition(a.layout[2])=='fit']
    return items,pairs,inputs
