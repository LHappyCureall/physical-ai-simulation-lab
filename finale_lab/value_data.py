"""V117 Monte Carlo labels and V118 matched-prefix counterfactuals."""
from dataclasses import dataclass

import numpy as np

from budget_lab.train import returns
from object_lab.observations import digest
from pose_lab.audit import read
from reserve_lab import robot as v116
from reserve_lab.reach_data import COHORTS as PREVIOUS
from tandem_lab.learn_data import SPLITS,load,partition
from . import value


COHORTS = (*PREVIOUS,(v116,))
BRANCH = value.DEST.parent/'branches'


@dataclass
class Example:
    layout: tuple
    wave: int
    arm: str
    push: int
    x: np.ndarray
    y: np.ndarray


def labels(z):
    state,ticks,goal = (z[k] for k in ('state','ticks','goal'))
    reward,success,_ = returns(state,ticks,goal)
    if len(reward)!=len(z['actions']) or len(reward)>5:
        raise ValueError('Incomplete action record')
    error = float(np.linalg.norm(state[-1,0,:2].astype(float)-goal)*1000.)
    return {j:np.array([float(success),reward[j],max(0.,error-10.)])/value.SCALE
            for j in range(3,len(reward))}


def examples(log,z,layout,wave,mode,*,source=None):
    """Only the replayed fourth command uses the source observation and material fit."""
    if len(z['actions'])<4:
        return
    for j,y in labels(z).items():
        plan = log['plans'][j]
        h = plan['horizon']
        f = h['finalists'][h['selected']]
        if not f['feasible'] or not np.allclose(z['actions'][j],f['commands'][0],atol=1.e-8,rtol=0.):
            raise ValueError('Dispatch differs from the verified first command')
        obs,mu = z['observed'],plan['estimated_friction']
        if j==3 and source is not None:
            orig,data = source
            obs = data['observed']
            record = orig['plans'][j]
            mu = record['estimated_friction']
            candidate = record['horizon']['finalists'][h['selected']]
            if (not candidate['feasible'] or candidate['commands'][0]!=f['commands'][0] or
                    candidate['path'][0]!=f['path'][0]):
                raise ValueError('Restart uses a different candidate')
        x = value.features(obs[j],obs[0],z['goal'],5-j,mu,np.array(f['commands'][:1]),
                           np.array(f['path'][:1]))[0]
        yield Example(layout,wave,mode,j+1,x,y)


def history():
    items,inputs = [],{}
    for wave,group in enumerate(COHORTS):
        for module in group:
            base = module.ROOT
            expected = read(base/'scores/sources.json')
            modes = ('v112','full') if module is v116 else ('v46','full')
            for s in SPLITS:
                for i in range(27):
                    for mode in modes:
                        stem = base/f'paired/{s}/{mode}-{i:03d}'
                        log,z = load(stem,inputs,base,expected)
                        if (log['split'],log['case'],log['mode'])!=(s,i,mode):
                            raise ValueError('Mislabeled source')
                        items.extend(examples(log,z,(base.name,s,i),wave,mode))
    return items,inputs


def eligibility(report):
    if report['translation_mm']!=2. or report['rotation_deg']!=5.:
        raise ValueError('Changed matched-prefix gate')
    rows = {}
    for row in report['rows']:
        key = row['split'],row['case']
        keep = row['translation_mm']<=2. and row['rotation_deg']<=5.
        if key in rows or row['eligible'] is not keep:
            raise ValueError('Ambiguous restart eligibility')
        rows[key] = row
    if report['pairs']!=len(rows) or report['retained']!=sum(r['eligible'] for r in rows.values()):
        raise ValueError('Unexpected restart counts')
    return rows


def select(full,suffix):
    """Use one matched source at most once, independent full rollouts first."""
    a,b = eligibility(full),eligibility(suffix)
    if set(a)!=set(b):
        raise ValueError('Restart and checkpoint rosters differ')
    chosen,seen = {},set()
    for key,r in a.items():
        layout = key[0],r['source']
        if (r['source']!=b[key]['source'] or not 0<=r['source']<22 or layout in seen):
            raise ValueError('Duplicate, held-out or mismatched replay layout')
        seen.add(layout)
        if r['eligible']:
            chosen[key] = 'branches'
        elif b[key]['eligible']:
            chosen[key] = 'checkpoints'
    return chosen


def manifests(s,reports,audit_files):
    previous = None
    rows = {}
    for name,report in reports.items():
        folder = value.DEST.parent/name/s
        meta = read(folder/'manifest.json')
        sha = digest(folder/'manifest.json')
        audit_files[name+'/'+s+'/manifest.json'] = sha
        names = [f'{arm}-{i:03d}' for i in range(len(meta['sources'])) for arm in ('stay','swap')]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or meta['split']!=s or meta['recordings']!=names or meta['block']!=name
                or report['files'][s+'/manifest.json']!=sha):
            raise ValueError('Incomplete branch panel')
        if previous is not None and any(meta[k]!=previous[k] for k in ('sources','swaps','source_sha256')):
            raise ValueError('Inconsistent source or alternative')
        previous = meta
        rows[name] = meta
    return rows


def branches(items,inputs):
    """Only audited, matched, fit-only pairs replace an archived V116 full rollout."""
    from .checkpoint import stitch
    panels = ('branches','checkpoints')
    reports = {k:read(value.DEST.parent/k/'audit.json') for k in panels}
    chosen = select(*(reports[k] for k in panels))
    audit_files = {k+'/audit.json':digest(value.DEST.parent/k/'audit.json') for k in panels}
    scheduled = eligibility(reports['branches'])
    used,seen = set(),set()
    pairs,new,roster = [],[],[]
    expected = read(v116.ROOT/'scores/sources.json')
    for s in SPLITS:
        manifests_by_panel = manifests(s,reports,audit_files)
        for i,index in enumerate(manifests_by_panel['branches']['sources']):
            layout = v116.ROOT.name,s,index
            if scheduled[s,i]['source']!=index or layout in seen:
                raise ValueError('Changed source order')
            seen.add(layout)
            if (s,i) not in chosen:
                continue
            panel = chosen[s,i]
            meta = manifests_by_panel[panel]
            folder = value.DEST.parent/panel/s
            stem = v116.ROOT/f'paired/{s}/full-{index:03d}'
            source = load(stem,inputs,v116.ROOT,expected)
            if digest(stem.with_suffix('.json'))!=meta['source_sha256'][i]:
                raise ValueError('Changed V116 source')
            original = source[1]
            pair,commands = [],[]
            for arm in ('stay','swap'):
                log,z = load(folder/f'{arm}-{i:03d}',inputs,folder.parent,reports[panel]['files'])
                if (log['split'],log['case'],log['mode'])!=(s,i,arm):
                    raise ValueError('Mislabeled physical fork')
                if panel=='checkpoints':
                    log,z = stitch(log,z,*source)
                pick = source[0]['plans'][3]['horizon']['selected'] if arm=='stay' else meta['swaps'][i]
                if len(z['actions'])<4 or log['plans'][3]['horizon']['selected']!=pick:
                    raise ValueError('Restart differs from its prescribed action')
                np.testing.assert_array_equal(original['goal'],z['goal'])
                np.testing.assert_allclose(original['actions'][:3],z['actions'][:3],atol=1.e-8,rtol=0.)
                commands.append(z['actions'][3])
                branch = list(examples(log,z,layout,3,arm,source=source))
                pair.append(branch[0])
                new.extend(branch)
            if (not np.allclose(commands[0],original['actions'][3],atol=1.e-8,rtol=0.) or
                    np.allclose(*commands,atol=1.e-8,rtol=0.)):
                raise ValueError('Invalid reference and alternative commands')
            pairs.append(tuple(pair))
            used.add(layout)
            roster.append(dict(split=s,case=i,source=index,panel=panel))
    if len(seen)!=len(scheduled) or not pairs or len(pairs)!=len(chosen):
        raise ValueError('Incomplete or empty matched branch panel')
    selected = [r for r in items if not (r.layout in used and r.arm=='full')]
    counts = {k:sum(r['panel']==k for r in roster) for k in panels}
    return selected+new,pairs,dict(files=audit_files,layouts=len(seen),eligible=len(pairs),
                                   replaced=len(items)-len(selected),new=len(new),used=counts,roster=roster)


def arrays(rows):
    return (np.array([r.x for r in rows]),np.array([r.y for r in rows]),
            np.array([r.wave for r in rows]),np.array([partition(r.layout[2]) for r in rows]))
