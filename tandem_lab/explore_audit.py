"""Verify every restored command and measure the price of moving a neighbor."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from budget_lab.branch_score import delta,run_one
from horizon_lab.score_metrics import measurements
from lateral_lab import planner,robot
from lateral_lab.learn import frame
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from unified_lab.arm_score import _scan
from . import explore


def pair(folder,meta,spec,scan,models,archive,branch,controller,bench):
    s,i = meta['split'],spec['case']
    path = branch.source(s,i)
    for ext,sha in spec['hashes'].items():
        if archive[path.with_suffix('.'+ext).relative_to(bench.ROOT).as_posix()]!=sha:
            raise ValueError('Source hash mismatch')
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as data:
        src = dict(data)
    original = read(path.with_suffix('.json'))
    physical,_ = measurements(src)
    along,normal = frame(src['state'][0],src['goal'])
    out = dict(split=s,case=i,push=2,archived_pass=physical['success'],
               switch=spec['switch'],gap_mm=spec['gap_mm'],overruled=spec.get('overruled'))
    copies = []
    for mode in explore.MODES:
        report,z = run_one(folder,spec,mode,src,original,meta,scan,models,
                            branch=branch,robot=bench,planner=controller)
        index = spec['selected' if mode=='factual' else 'alternative']
        # An intervention may replan with a different candidate generator.
        plan = (spec.get('counterfactual',original['plans'][1]) if mode=='alternative'
                else original['plans'][1])
        f = plan['horizon']['finalists'][index]
        error = (z['state'][[z['ticks'][2],-1],0,:2]-src['goal'])*1000.
        report.update(index=index,body=f['body'],along_mm=(error@along).tolist(),
                      across_mm=(error@normal).tolist())
        out[mode] = report
        copies.append(z)
    a,b = copies
    t = int(src['ticks'][1])
    for key in ('state','q'):
        np.testing.assert_array_equal(a[key][t],b[key][t])
    np.testing.assert_allclose(a['tcp'][t],b['tcp'][t],atol=1.e-6,rtol=0.)
    out['vision_delta'] = delta(a['observed'][1],b['observed'][1])
    if spec['switch']!=(out['factual']['body']!=out['alternative']['body']):
        raise ValueError('Incorrect label')
    return out


def summarize(cases):
    switches = [c for c in cases if c['switch']]
    def totals(rows):
        return dict(passes=sum(a['joint'] for a in rows),
                    breaches=sum(a['peak_mm']>20. for a in rows),
                    mean_final_mm=float(np.mean([a['final_mm'] for a in rows])))
    groups = {m:totals([c[m] for c in cases]) for m in explore.MODES}
    for label,neighbor in [('target',False),('neighbor',True)]:
        rows = [c[m] for c in switches for m in explore.MODES if bool(c[m]['body'])==neighbor]
        if len(rows)!=len(switches):
            raise ValueError('Unmatched object switches')
        groups[label] = totals(rows) if rows else None
    return dict(pairs=len(cases),switches=len(switches),groups=groups,
                gains=sum(c['alternative']['joint'] and not c['factual']['joint'] for c in cases),
                losses=sum(c['factual']['joint'] and not c['alternative']['joint'] for c in cases),
                repeat_changes=sum(c['factual']['joint']!=c['archived_pass'] for c in cases),
                max_repeat_mm=max(c['factual']['repeat_final']['mm'] for c in cases))


def audit(root=explore.ROOT,publish=False,splits=explore.DESIGN,*,
          branch=explore,controller=planner,bench=robot):
    path = root/'results.json'
    if publish and (path.exists() or tuple(splits)!=explore.DESIGN):
        raise ValueError('Publish only a new, complete exploration report')
    archive = read(bench.ROOT/'scores/sources.json')
    models = controller.load_models()
    controller.warmup(models,None,gpu=False)
    cases,files = [],{}
    try:
        for s in splits:
            folder = root/s
            design = branch.schedule(s)
            meta = read(folder/'manifest.json')
            expected = [f"{m}-{r['case']:03d}" for r in design['cases'] for m in r['order']]
            if (meta['recordings']!=expected or (folder/'complete.txt').read_text().strip()!='OK'
                    or (folder/'failed.txt').exists() or read(folder/'schedule.json')!=design
                    or any(meta[key]!=val for key,val in design.items())):
                raise ValueError('Invalid branch schedule')
            scan = _scan(folder/'scan.npz',meta['scan_sha256'])
            cases.extend(pair(folder,meta,item,scan,models,archive,branch,controller,bench) for item in design['cases'])
            files.update({s+'/'+p.name:digest(p) for p in sorted(folder.iterdir())
                          if p.suffix in ('.npz','.json')})
    finally:
        models[2]['engine'].close()
    report = dict(cases=cases,summary=summarize(cases),files=files)
    if publish:
        save(path,report)
    elif tuple(splits)==explore.DESIGN:
        compare(report,read(path),'Exploration replay')
    print(report['summary'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=explore.ROOT)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--splits',nargs='+',default=explore.DESIGN,choices=explore.DESIGN)
    audit(**vars(cli.parse_args()))
