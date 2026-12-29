"""V121–122. Stroke-local exposure and future discounted reward under recorded commands."""
from dataclasses import dataclass

import numpy as np

from budget_lab.train import returns
from finale_lab import robot as v120
from finale_lab.value_data import COHORTS as PRIOR, v116
from object_lab.observations import digest
from pose_lab.audit import read
from tandem_lab.learn_data import SPLITS,load,partition
from . import early


COHORTS = (*PRIOR[:3],(v116,v120))
BRANCH = early.DEST.parent/'checkpoints'


@dataclass
class Example:
    layout: tuple
    wave: int
    arm: str
    push: int
    x: np.ndarray
    y: np.ndarray


def labels(z):
    """The breach and peak labels cover this stroke. The return includes future strokes."""
    state,ticks,goal = (z[k] for k in ('state','ticks','goal'))
    reward,_,_ = returns(state,ticks,goal)
    if len(reward)!=len(z['actions']) or len(reward)>5:
        raise ValueError('Incomplete action record')
    peers = state[:,1:,:2].astype(float)
    mm = np.linalg.norm(peers-peers[0],axis=-1).max(1)*1000.
    rows = {}
    for j in range(1,min(3,len(reward))):
        peak = mm[ticks[j]:ticks[j+1]+1].max()
        rows[j] = np.array([float(peak>20.),peak,reward[j]])
    return rows


def example(log,z,j,y,layout,wave,mode,source=None):
    """Forked arms share the exact observation and original action proposals."""
    h = log['plans'][j]['horizon']
    f = h['finalists'][h['selected']]
    if (not f['feasible'] or
            not np.allclose(z['actions'][j],f['commands'][0],atol=1.e-8,rtol=0.)):
        raise ValueError('Unverified first command')
    if source is not None:
        log,z = source
        if log['plans'][j]['horizon']['finalists'][h['selected']]!=f:
            raise ValueError('Changed fork proposal')
    x = early.features([f],z['observed'][j],z['observed'][0],z['goal'],5-j,
                       log['plans'][j]['estimated_friction'])[0]
    return Example(layout,wave,mode,j+1,x,y)


def history():
    rows,inputs = [],{}
    for wave,group in enumerate(COHORTS):
        for module in group:
            base = module.ROOT
            expected = read(base/'scores/sources.json')
            baseline = 'v116' if module is v120 else 'v112' if module is v116 else 'v46'
            for s in SPLITS:
                for i in range(27):
                    for mode in (baseline,'full'):
                        stem = base/f'paired/{s}/{mode}-{i:03d}'
                        log,z = load(stem,inputs,base,expected)
                        if (log['split'],log['case'],log['mode'])!=(s,i,mode):
                            raise ValueError('Mislabeled source')
                        for j,y in labels(z).items():
                            rows.append(example(log,z,j,y,(base.name,s,i),wave,mode))
    return rows,inputs


def branches(rows,inputs):
    """Replace the selected historical label with two fresh measured actions."""
    from .checkpoint import stitch
    report = read(BRANCH/'audit.json')
    roster = {(r['split'],r['case']):r for r in report['rows']}
    if len(roster)!=len(report['rows']) or len(roster)!=report['pairs'] or report['retained']!=len(roster):
        raise ValueError('Duplicated or rejected branches')
    files = {'audit.json':digest(BRANCH/'audit.json')}
    originals = read(v120.ROOT/'scores/sources.json')
    pairs,selected,origin = [],[],set()
    for s in SPLITS:
        folder = BRANCH/s
        meta = read(folder/'manifest.json')
        name = s+'/manifest.json'
        files[name] = digest(folder/'manifest.json')
        names = [f'{side}-{i:03d}' for i in range(len(meta['sources'])) for side in ('stay','swap')]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or meta['split']!=s or meta['recordings']!=names or meta['block']!='checkpoints'
                or report['files'][name]!=files[name]):
            raise ValueError('Incomplete intervention panel')
        for i,index in enumerate(meta['sources']):
            r = roster[s,i]
            j = meta['prefixes'][i]
            layout = v120.ROOT.name,s,index
            if (not r['eligible'] or layout in origin or not 0<=index<22 or
                    (r['source'],r['prefix'],r['push'])!=(index,j,j+1) or j not in (1,2)
                    or r['translation_mm']>.01 or r['rotation_deg']>.01 or r['velocity_max']>1.e-5):
                raise ValueError('Invalid branch origin')
            origin.add(layout)
            stem = v120.ROOT/f'paired/{s}/full-{index:03d}'
            source = load(stem,inputs,v120.ROOT,originals)
            if digest(stem.with_suffix('.json'))!=meta['source_sha256'][i]:
                raise ValueError('Changed historical command')
            pair,actions = [],[]
            for arm in ('stay','swap'):
                log,z = load(folder/f'{arm}-{i:03d}',inputs,BRANCH,report['files'])
                if (log['split'],log['case'],log['mode'],log['source'],log['prefix'])!=(s,i,arm,index,j):
                    raise ValueError('Wrong physical restart')
                joined,stream = stitch(log,z,*source)
                h = source[0]['plans'][j]['horizon']
                pick = h['selected'] if arm=='stay' else meta['swaps'][i]
                if joined['plans'][j]['horizon']['selected']!=pick or r[arm]['selected']!=pick:
                    raise ValueError('Selected action mismatch')
                y = labels(stream)[j]
                pair.append(example(joined,stream,j,y,layout,3,arm,source))
                actions.append(stream['actions'][j,:4])
            if np.abs(actions[1]-actions[0]).max()<.004-1.e-8:
                raise ValueError('Insufficient command separation')
            pairs.append(tuple(pair))
            selected.append(dict(split=s,case=i,source=index,push=j+1,
                                 stay=pair[0].y.tolist(),swap=pair[1].y.tolist()))
    if not pairs or len(pairs)!=len(roster):
        raise ValueError('Incomplete measured pairs')
    used = {(a.layout,a.push) for a,b in pairs}
    keep = [r for r in rows if not (r.arm=='full' and (r.layout,r.push) in used)]
    if len(rows)-len(keep)!=len(pairs):
        raise ValueError('Missing historical decisions')
    return keep+[r for ab in pairs for r in ab],pairs,dict(files=files,roster=selected,pairs=len(pairs))


def arrays(rows):
    return (np.array([r.x for r in rows]),np.array([r.y for r in rows]),
            np.array([r.wave for r in rows]),np.array([partition(r.layout[2]) for r in rows]))
