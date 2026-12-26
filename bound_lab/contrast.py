"""Matched open-loop restarts at every V82 vs V78 and V83 vs V79 command change."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from drive_lab.sweep import run as execute, trial
from object_lab.observations import digest
from pose_lab.audit import compare, read
from . import robot
from .score_protocol import changes, roster, verify_cases, winners


def alternatives(study, policy):
    """Use all and only commanded differences. No success or final error enters selection."""
    verify_cases(study, 'paired')
    rows = []
    for (s,i),case in zip(roster('paired'), study['cases'], strict=True):
        for search in case['full']['searches']:
            if not changes(search).get('v78', {}).get('command'):
                continue
            pool = search['review']
            best = winners(pool)
            rows.append((s,i,search['stroke'],'v78',[pool[best[k]]['first'] for k in ('full','v78')]))
    for event in policy['comparisons']['v79_to_v83']['changes']:
        s,i = event['layout'].split('-')
        pair = [event['command'][k] for k in ('v83','v79')]
        if pair[0] != pair[1]:
            rows.append((s,int(i),event['push']-1,'v79',pair))
    tags = [tuple(r[:4]) for r in rows]
    if len(tags) != len(set(tags)):
        raise ValueError('Duplicate checkpoint change')
    for model,count in (('v78',study['full']['rerank']['overall']['changed']['v78']['commands']),
                        ('v79',policy['comparisons']['v79_to_v83']['command_changes'])):
        if sum(r[3]==model for r in rows) != count:
            raise ValueError('Incomplete set of changed commands')
    return rows


def schedule(root, split):
    source = root/'paired'/split
    src = root/'scores/paired.json'
    pol = root/'policy.json'
    cases = alternatives(read(src),read(pol))
    rows = []
    for j,(s,i,k,key,pair) in enumerate(cases):
        if s != split:
            continue
        stem = source/f'full-{i:03d}'
        h = read(stem.with_suffix('.json'))['plans'][k]['horizon']
        feasible = [f['commands'][0] for f in h['finalists'] if f['feasible']]
        if pair[0] == pair[1] or not all(cmd in feasible for cmd in pair):
            raise ValueError('Expected two different verified commands')
        with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
            np.testing.assert_array_equal(z['actions'][k],pair[0])
            t = z['ticks'][k]
            delta = z['goal']-z['state'][t,0,:2].astype(float)
            distance = float(np.linalg.norm(delta))
            if distance < 1.e-10:
                raise ValueError('Undefined goal direction')
        rows.append(dict(case=i, at=k, prior=key, commands=pair, order=[j%2,1-j%2],
                         tag=f'{key}-{i:03d}-{k+1}', direction=(delta/distance).tolist(),
                         start_mm=1000.*distance,
                         hashes=[digest(stem.with_suffix(e)) for e in ('.npz','.json')]))
    return dict(split=split, rows=rows, paired=digest(src), policy=digest(pol),
                source_scan=digest(source/'scan.npz'), model=digest(robot.DRIVE))


def run(args):
    execute(args, robot=robot, schedule=schedule)


def audit(root, publish=False):
    from object_lab.arm_score import _physical_readback
    from object_lab.score import save
    from unified_lab.arm_score import _scan

    path = root/'contrast/results.json'
    if publish and path.exists():
        raise FileExistsError(path)
    pairs = []
    for s in robot.FAMILIES:
        src = root/'paired'/s
        folder = root/'contrast'/s
        if (folder/'complete.txt').read_text().strip() != 'OK':
            raise ValueError('Incomplete matched interventions')
        design = schedule(root,s)
        recorded = read(folder/'schedule.json')
        compare(design, recorded, 'Changed command panel')
        meta = read(folder/'manifest.json')
        if meta['hz'] != 240 or meta['split'] != s or len(meta['records']) != 2*len(design['rows']):
            raise ValueError('Mismatched manifest')
        _scan(folder/'scan.npz',meta['scan_sha256'])
        _scan(src/'scan.npz',design['source_scan'])
        layouts = robot.protocol('paired')[2](s)
        records = iter(meta['records'])
        for spec in design['rows']:
            i = spec['case']
            shots = [None,None]
            with np.load(src/f'full-{i:03d}.npz', allow_pickle=False) as z:
                archive = {k:z[k] for k in ('ticks','state','q','tcp','goal')}
            for j in spec['order']:
                mark = next(records)
                name = spec['tag']+f'-{j}.npz'
                if mark['file'] != name or digest(folder/name) != mark['sha256']:
                    raise ValueError('Wrong command trace')
                _physical_readback(meta,mark['properties'],layouts[i][2])
                with np.load(folder/name,allow_pickle=False) as z:
                    row = trial(z,archive,spec,j)
                    err = z['state'][-1,0,:2].astype(float)-archive['goal']
                    row['miss_mm'] = float(np.linalg.norm(err)*1000.)
                    row['pass_after_push'] = row['miss_mm']<=10. and not row['breach']
                    shots[j] = row
            pairs.append(dict(split=s,case=i,push=spec['at']+1,prior=spec['prior'],
                              start_mm=spec['start_mm'],deployed=shots[0],previous=shots[1]))
    summary = {}
    for key in ('v78','v79'):
        group = [r for r in pairs if r['prior']==key]
        summary[key] = dict(
            restarts=len(group),
            closer=sum(r['deployed']['miss_mm']<r['previous']['miss_mm'] for r in group),
            **{v:dict(breaches=sum(r[v]['breach'] for r in group),
                      passes=sum(r[v]['pass_after_push'] for r in group)) for v in ('deployed','previous')})
    result = dict(summary=summary,cases=pairs)
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'Checkpoint interventions')
    print(summary)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
