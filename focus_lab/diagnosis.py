"""Exploratory paired failure and timing audit. This module never changes a controller."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from .score_protocol import BASELINE, FAMILIES, verify_cases


def outcome(r):
    along, across = r['longitudinal_mm'], r['transverse_mm']
    if not np.isclose(np.hypot(along, across), r['final_mm'], rtol=0., atol=1.e-6):
        raise ValueError('Axis projections do not reproduce the terminal distance')
    if (r['final_mm'] <= 10. and r['peak_mm'] <= 20.) != r['success']:
        raise ValueError('Inconsistent outcome')
    if r['success']:
        return 'pass'
    if r['peak_mm'] > 20.:
        return 'drift'
    if abs(across) > abs(along):
        return 'lateral'
    return 'short' if along < 0 else 'long'


def displacement(x, y):
    """Compare contact start and end positions, ignoring the commanded duration."""
    delta = np.subtract(x[:4], y[:4]).reshape(2, 2)
    return float(1000.*np.linalg.norm(delta, axis=1).max())


def trial(c):
    a, b = [c[m] for m in BASELINE]
    if a['probe']['sha256'] != b['probe']['sha256']:
        raise ValueError('A probe differs between arms')
    labels = [outcome(r) for r in (a, b)]
    arm = ('both' if a['success'] and b['success'] else 'lost' if a['success']
           else 'gained' if b['success'] else 'neither')
    d = (displacement(a['actions'][1],b['actions'][1])
         if min(len(r['actions']) for r in (a,b))>=2 else None)
    changed = d is not None and d > 1.
    k = next((j for j, (x, y) in enumerate(zip(a['actions'][1:], b['actions'][1:]), 2)
              if displacement(x, y) > 1.), None)
    return dict(split=c['split'], case=c['case'], pair=arm, v128=labels[0], full=labels[1],
                second_endpoint_delta_mm=d, second_over_1mm=changed, first_over_1mm=k,
                same_length=len(a['actions'])==len(b['actions']),
                recovered_target=any(0 in f['recovered'] for f in b['preflight']),
                unresolved=any(f['valid_poses']<3 for f in b['preflight']),
                fine=any(np.hypot(f['fine_along_mm'],f['fine_left_mm'])>1.e-6 for f in b['servo']),
                finish=b['status'], calls=[r['planning_ms'] for r in (a,b)])


def timing(rows, draws, second):
    """Keep arms paired and keep all calls within a layout together."""
    bands = []
    point = []
    for arm in range(2):
        a = np.full((len(rows), 5), np.nan)
        for i, r in enumerate(rows):
            v = r['calls'][arm]
            if not 1<=len(v)<=5 or not np.isfinite(v).all() or min(v)<0.:
                raise ValueError('Bad call timing')
            a[i,:len(v)] = v
        group = a[:,1:2] if second else a
        if second and not np.isfinite(group).all():
            raise ValueError('Missing second decision')
        point.append(float(np.nanpercentile(group,95)))
        # Pack ragged clocks before computing interpolated percentiles.
        batch = group[draws].reshape(len(draws),-1)
        length = np.isfinite(batch).sum(axis=1)
        batch.sort(axis=1)
        j, frac = np.divmod(95*(length-1),100)
        ix = np.arange(len(draws))
        lower = batch[ix,j]
        upper = batch[ix,np.minimum(j+1,length-1)]
        bands.append(lower + (upper-lower)*frac/100.)
    ci = lambda x: np.percentile(x,[2.5,97.5]).tolist()
    return dict(v128=point[0],full=point[1],delta_ms=point[1]-point[0],
                delta_ci95_ms=ci(bands[1]-bands[0]),full_ci95_ms=ci(bands[1]))


def summary(rows):
    def counts(q):
        return {key:dict(Counter(r[key] for r in q)) for key in ('pair','v128','full')}
    def subgroup(q):
        return dict(n=len(q),**counts(q))
    return dict(**counts(rows),
                by_family={s:subgroup([r for r in rows if r['split']==s]) for s in FAMILIES},
                first_change={str(j):subgroup([r for r in rows if r['first_over_1mm']==j])
                              for j in (2,3,4,5,None)},
                losses=subgroup([r for r in rows if r['pair']=='lost']),
                gains=subgroup([r for r in rows if r['pair']=='gained']),
                flags={f:subgroup([r for r in rows if r[f]]) for f in
                       ('second_over_1mm','recovered_target','unresolved','fine','same_length')})


def audit(root,publish=False):
    path = root/'scores/paired.json'
    study = read(path)
    verify_cases(study,'paired')
    rows = [trial(c) for c in study['cases']]
    if len(rows) != 108 or len(FAMILIES)!=4:
        raise ValueError('Expected four cohorts of 27')
    seed, n = 132081, 4000
    rng = np.random.default_rng(seed)
    draws = (rng.integers(27,size=(n,4,27))+np.arange(4)[None,:,None]*27).reshape(n,-1)
    calls = timing(rows,draws,False)
    second = timing(rows,draws,True)
    for m in BASELINE:
        np.testing.assert_allclose([calls[m],second[m]],
            [study[m]['all_calls']['p95_ms'],study['focus']['by_mode'][m]['calls'][1]['p95_ms']])
    report = dict(source=digest(path),seed=seed,bootstrap=n,
                  all_calls=calls,second=second,groups=summary(rows),rows=rows)
    dest = root/'diagnosis.json'
    if publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest,report)
    else:
        compare(report,read(dest),'Paired error diagnosis')
    print(calls,second,report['groups']['full'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
