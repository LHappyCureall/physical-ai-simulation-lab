"""Separate changes in the fourth search and the final shortlist from different resets."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from budget_lab.branch import history
from clearance_lab import planner as old
from clearance_lab.opportunity import available
from fidelity_lab.native import Verifier
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from reach_lab.robot import V33_WEIGHTS
from refine_lab.replay import check
from unified_lab.arm_score import _scan
from . import robot,planner


def replay(stem,models,baseline,layout):
    log = read(stem.with_suffix('.json'))
    if (log['mode']!='full' or log['split']!=stem.parent.name
            or stem.name!=f"full-{log['case']:03d}"):
        raise ValueError('Unmatched study')
    plans = log['plans']
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        data = {key:z[key] for key in ('observed','actions','ticks','paddle','goal')}
    goal = data['goal']
    rows = []
    for k,actual in enumerate(plans[3:],3):
        if 'horizon' not in actual:
            continue
        def predict(controller,weights,mode):
            events = history(weights[2],data,plans,k)
            return controller.plan(data['observed'][k],goal,5-k,weights,layout,mode,events)
        observed = predict(planner,models,'full')
        saved = dict(actual)
        saved.pop('planning_ms')
        check(observed,saved,'logged V68 decision')
        # On push four hold learning and rotation fixed. On push five compare
        # two complete searches, including their different frozen policies.
        other = predict(planner,models,'nofork') if k==3 else predict(old,baseline,'full')
        rows.append(dict(split=log['split'],case=log['case'],push=k+1,
                         comparison='nofork' if k==3 else 'v64',
                         full=available(observed,goal),other=available(other,goal),
                         changed=other['commands'][:1]!=observed['commands'][:1]))
    return rows


def counts(rows):
    hits = {key:sum(r[key]['hit'] for r in rows) for key in ('full','other')}
    both = sum(r['full']['hit'] and r['other']['hit'] for r in rows)
    return dict(searches=len(rows),hits=hits,both=both,full_only=hits['full']-both,
                other_only=hits['other']-both,changed=sum(r['changed'] for r in rows),
                feasible={k:sum(r[k]['feasible'] for r in rows) for k in hits},
                proposed={k:sum(r[k]['proposed'] for r in rows) for k in hits})


def audit(root,publish=False,split=None):
    dst = root/'alternatives.json'
    if publish and (split or dst.exists()):
        raise ValueError('Only a fresh full study can be published')
    models = planner.load_models()
    baseline = old.load_models()
    rows,files = [],{}
    engine = Verifier(V33_WEIGHTS,workers=3)
    models[2]['engine'] = baseline[2]['engine'] = engine
    try:
        for s in ((split,) if split else robot.FAMILIES):
            folder = root/'paired'/s
            meta = read(folder/'manifest.json')
            if (not (folder/'complete.txt').exists() or meta['block']!='paired'
                    or meta['model_sha256']!=digest(robot.MODEL)):
                raise ValueError('Unverified checkpoint or block')
            layout = _scan(folder/'scan.npz',meta['scan_sha256'])[2]
            for i in range(robot.BLOCKS['paired'][1]):
                stem = folder/f'full-{i:03d}'
                for ext in ('.npz','.json'):
                    f = stem.with_suffix(ext)
                    files[f.relative_to(root).as_posix()] = digest(f)
                rows.extend(replay(stem,models,baseline,layout))
    finally:
        engine.close()
    summary = {str(k):counts([r for r in rows if r['push']==k]) for k in [4,5]}
    result = dict(summary=summary,rows=rows,sources=files)
    if publish:
        save(dst,result)
    elif not split:
        compare(result,read(dst),'same-history forecast')
    print(summary)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--split',choices=robot.FAMILIES)
    audit(**vars(cli.parse_args()))
