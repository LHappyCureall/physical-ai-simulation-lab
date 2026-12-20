"""V49 matched-layout collection control. Replay both frozen learners on one V46 test set."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from horizon_lab.score_metrics import forecast
from object_lab.observations import digest
from object_lab.score import save
from passage_lab import planner as baseline
from pose_lab.audit import compare, read
from . import model, planner, robot, score


def fit(records, limit):
    """First N valid camera labels in order. Never read a test response."""
    result = model.Residual()
    for row in records:
        if result.count >= limit:
            break
        if row['observed_residual'] is not None:
            result.update(np.array(row['x']), np.array(row['observed_residual']))
    if result.count != limit or limit <= 0:
        raise ValueError('Missing training labels')
    result.freeze()
    return result


def touch(src, row):
    """Count actual target contacts separately from all intended target actions."""
    stem = f"{row['phase']}-{row['case']:03d}.npz"
    with np.load(src/stem,allow_pickle=False) as z:
        paddle,ticks = z['paddle'],z['ticks']
    intended = [a['stroke'] for a in row['actions'] if a['body'] == 0]
    return sum(float(paddle[ticks[k]:ticks[k+1],0].sum(dtype=np.float64)) > 1.e-7 for k in intended)


def estimates(src, row, predictors):
    if row['phase'] != 'test' or not all(m.frozen for m in predictors.values()):
        raise ValueError('Require an independent test and frozen models')
    stem = f"test-{row['case']:03d}"
    plans = read(src/(stem+'.json'))['plans']
    with np.load(src/(stem+'.npz'),allow_pickle=False) as z:
        observed,ticks,state = z['observed'],z['ticks'],z['state']
    records = []
    for item in row['actions']:
        if item['body'] != 0:
            continue
        k = item['stroke']
        cmd = np.array(plans[k]['commands'][0])
        original = np.array(plans[k]['predicted'][0])
        x = model.features(observed[k],cmd,original)
        projected = {name:m.predict(x,cmd,original) for name,m in predictors.items()}
        np.testing.assert_allclose(projected['active'],plans[k]['visual_model']['pose'],atol=1.e-6,rtol=0.)
        record = dict(stroke=k, v46=item['v46'])
        for name,pose in projected.items():
            result = forecast(pose,state[ticks[k+1]])
            record[name] = dict(xy_mm=result['target_error_mm'],rotation_deg=result['target_error_deg'])
        compare(record['active'],item['learned'],'active prediction')
        records.append(record)
    return dict(split=row['split'],case=row['case'],actions=records)


def difference(rows, first, second):
    """Score identical recorded actions. Resample whole layouts within each surface."""
    return score.paired_errors(rows,[r['actions'] for r in rows],first,second)


def audit(root,publish=False):
    control = root/'passive'
    dest = control/'comparison.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    # Rebuild the original experiment before trusting its selected actions or scores.
    score.audit(root)
    active = read(root/'scores.json')
    sources = score.sources(control)
    rows, collection = [], {}
    models = baseline.load_models()
    baseline.warmup(models,None,gpu=False)
    try:
        for s in robot.SPLIT:
            agent = planner.Agent(passive=True)
            passive = score.cohort(control,s,models,passive_agent=agent)
            train = [r for r in active['cases'] if r['split']==s and r['phase']=='explore']
            test = [r for r in active['cases'] if r['split']==s and r['phase']=='test']
            if [r['case'] for r in train] != [r['case'] for r in passive]:
                raise ValueError('Different collection layouts')
            collection[s] = {}
            for key,folder,group in [('active',root/s,train),('passive',control/s,passive)]:
                meta = read(folder/'manifest.json')
                if meta['isaac'] != read(root/s/'manifest.json')['isaac']:
                    raise ValueError('Different simulators')
                if any(r['phase']!='explore' for r in group):
                    raise ValueError('Invalid training cohort')
                collection[s][key] = dict(layouts=len(group),strokes=sum(r['strokes'] for r in group),
                    joint=sum(r['joint'] for r in group),breaches=sum(r['peak_mm']>20 for r in group),
                    target_actions=sum(a['body']==0 for r in group for a in r['actions']),
                    touches=sum(touch(folder,r) for r in group),labels=meta['freeze']['updates'])
            for r in train:
                name = f"explore-{r['case']:03d}.npz"
                with np.load(root/s/name,allow_pickle=False) as a, np.load(control/s/name,allow_pickle=False) as b:
                    for key in ('initial','goal'):
                        np.testing.assert_array_equal(a[key],b[key])
            labels = read(root/s/'labels.json')
            n = collection[s]['active']['labels']
            matched = min(n, agent.model.count)
            predictors = dict(active=fit(labels,n),passive=agent.model,
                              active_equal=fit(labels,matched),passive_equal=fit(agent.feedback,matched))
            rows.extend(estimates(root/s,r,predictors) for r in test)
            collection[s]['test_touches'] = sum(touch(root/s,r) for r in test)
    finally:
        models[2]['engine'].close()
    if sources != score.sources(control) or score.sources(root) != active['sources']:
        raise ValueError('Captures changed while scoring')
    pairs = [('v46','passive'), ('passive','active'), ('passive_equal','active_equal')]
    summary = {f'{x}_vs_{y}':difference(rows,x,y) for x,y in pairs}
    by_surface = {s:difference([r for r in rows if r['split']==s],'passive','active') for s in robot.SPLIT}
    result = dict(active_report=digest(root/'scores.json'),sources=sources,collection=collection,
                  summary=summary,by_surface=by_surface,test=rows,seed=score.SEED,bootstrap=score.DRAWS)
    if publish:
        save(dest,result)
    else:
        compare(result,read(dest),'V49 acquisition control')
    return dict(collection=collection,summary=summary,by_surface=by_surface)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    print(json.dumps(audit(args.root,args.publish),indent=2,allow_nan=False))
