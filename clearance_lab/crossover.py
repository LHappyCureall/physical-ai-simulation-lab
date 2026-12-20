"""Let both final-push planners see each original four-push history."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from budget_lab.branch import history
from fidelity_lab.native import Verifier
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from reach_lab.robot import V33_WEIGHTS
from refine_lab.replay import check
from unified_lab.arm_score import _scan
from . import planner,robot
from .opportunity import available


def replan(stem,mode,models,geometry):
    record = read(stem.with_suffix('.json'))
    if (record['mode']!=mode or record['split']!=stem.parent.name
            or f"{mode}-{record['case']:03d}"!=stem.name):
        raise ValueError('Unexpected source trajectory')
    plans = record['plans']
    if len(plans)!=5 or 'horizon' not in plans[-1]:
        return None
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
        z = {k:data[k] for k in ('observed','actions','ticks','paddle','goal')}
    goal = z['goal']
    results = {}
    for controller in ('v46','full'):
        events = history(models[2],z,plans,4)
        plan = planner.plan(z['observed'][4],goal,1,models,geometry,controller,events)
        if controller==mode:
            old = dict(plans[-1])
            old.pop('planning_ms')
            check(plan,old,'fifth decision')
        results[controller] = available(plan,goal)
    return dict(split=record['split'],case=record['case'],**results)


def summarize(rows):
    both = sum(r['v46']['hit'] and r['full']['hit'] for r in rows)
    a,b = [sum(r[m]['hit'] for r in rows) for m in ('v46','full')]
    return dict(n=len(rows),both=both,v46_only=a-both,full_only=b-both,neither=len(rows)-a-b+both)


def audit(root,publish=False):
    dst = root/'crossover.json'
    if publish and dst.exists():
        raise FileExistsError(dst)
    models = planner.load_models()
    models[2]['engine'] = Verifier(V33_WEIGHTS,workers=3)
    rows = {'v46':[],'full':[]}
    sources = {}
    try:
        for s in robot.FAMILIES:
            folder = root/'paired'/s
            meta = read(folder/'manifest.json')
            geometry = _scan(folder/'scan.npz',meta['scan_sha256'])[2]
            if not (folder/'complete.txt').is_file() or meta['model_sha256']!=digest(robot.MODEL):
                raise ValueError('Incorrect input')
            for mode in rows:
                for i in range(robot.BLOCKS['paired'][1]):
                    stem = folder/f'{mode}-{i:03d}'
                    for ext in ('.npz','.json'):
                        src = stem.with_suffix(ext)
                        sources[src.relative_to(root).as_posix()] = digest(src)
                    entry = replan(stem,mode,models,geometry)
                    if entry is not None:
                        rows[mode].append(entry)
    finally:
        models[2]['engine'].close()
    expected = [(r['split'],r['case'],r['full']) for r in read(root/'opportunity.json')['rows'] if r['push']==5]
    compare([(r['split'],r['case'],r['full']) for r in rows['full']],expected,'V64 fifth searches')
    report = dict(summary={k:summarize(v) for k,v in rows.items()},rows=rows,sources=sources)
    if publish:
        save(dst,report)
    else:
        compare(report,read(dst),'fifth crossover')
    print(report['summary'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
