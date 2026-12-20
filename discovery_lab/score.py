"""Reconstruct V49 camera labels, replay every search and measure fixed-action errors."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from horizon_lab.score_metrics import forecast, measurements
from object_lab.arm_score import _physical_readback, _hand_impulses
from object_lab.observations import digest
from object_lab.score import save
from passage_lab import planner as baseline, servo
from pose_lab.arm_score import _evidence, _pose_error
from pose_lab.audit import compare, read
from refine_lab.replay import episode
from sequence_lab.score import _check_log
from unified_lab.arm_score import _scan
from . import planner, robot


SEED = 49087
DRAWS = 5000


def measure(src, stem, meta, phase, split, case, layout, scan, *, passive=False):
    initial,goal,props = layout
    log = read(src/(stem+'.json'))
    if (log['split'],log['mode'],log['case']) != (split,phase,case):
        raise ValueError('Wrong recording identity')
    with np.load(src/(stem+'.npz'),allow_pickle=False) as archive:
        z = {k:archive[k] for k in ('ticks','actions','state','q','tcp','phase','paddle','contact',
                                   'command_id','observed','initial','goal','K','T','hz')}
    np.testing.assert_allclose(z['initial'],initial,atol=1.e-7,rtol=0.)
    np.testing.assert_allclose(z['goal'],goal,atol=1.e-7,rtol=0.)
    for k,value in zip(('K','T'),scan[:2]):
        np.testing.assert_array_equal(z[k],value)
    _check_log(z,log,robot.BUDGET)
    _physical_readback(meta,log['properties'],props)
    _evidence(z,log)
    np.testing.assert_allclose(_hand_impulses(z['ticks'],z['paddle']),log['hand_impulse_Ns'],
                               atol=1.e-9,rtol=0.)
    if (_pose_error(z['state'][0,:,:7],initial) > [1.,1.]).any():
        raise ValueError('Invalid reset')
    np.testing.assert_allclose(np.linalg.norm(z['state'][...,3:7],axis=2),1.,atol=1.e-5)
    physical,strokes = measurements(z)
    actions = []
    for k in range(1,len(strokes)):
        plan = log['plans'][k]
        h = plan['horizon']
        f = h['finalists'][h['selected']]
        if (not f['feasible'] or f['peak_mm'] > 20. or f['commands'] != plan['commands']
                or f['path'] != plan['predicted']):
            raise ValueError('Execution or physical screen mismatch')
        options = plan.get('exploration')
        if phase == 'test' or passive:
            feasible = [j for j,r in enumerate(h['finalists']) if r['feasible']]
            if options is not None or h['selected'] != min(feasible,key=lambda j:h['finalists'][j]['cost_m']):
                raise ValueError('Test action differs from V46')
        elif not options or options['selected'] != h['selected']:
            raise ValueError('Missing exploration decision')
        changed = (options is not None and options['baseline'] != options['selected'])
        choice = options is not None and len(options['candidates']) > 1
        if changed and not choice:
            raise ValueError('Unexplained intervention')
        ref = plan['predicted'][0]
        adapted = plan['visual_model']
        actual = z['state'][z['ticks'][k+1]]
        observed = z['observed'][k+1]
        def errors(p):
            item = forecast(p,actual)
            return dict(xy_mm=item['target_error_mm'],rotation_deg=item['target_error_deg'])
        visual = _pose_error(observed[:1],actual[:1,:7])
        actions.append(dict(stroke=k,body=h['body'],choice=choice,changed=changed,
                            camera_xyz_mm=float(visual[0,0]) if len(visual) else None,
                            camera_deg=float(visual[0,1]) if len(visual) else None,
                            contact=strokes[k]['target_pair'],updates=adapted['updates'],
                            v46=errors(ref),learned=errors(adapted['pose'])))
    return dict(split=split,phase=phase,case=case,status=log['status'],strokes=len(strokes),
                joint=physical['success'],peak_mm=physical['peak_mm'],final_mm=physical['final_mm'],
                actions=actions)


def verify_freeze(src,agent,meta):
    frozen = read(src/'freeze.json')
    expected = dict(updates=agent.model.count,after=robot.PHASES['explore'][1],
                    weights=digest(src/'weights.npz'),labels=digest(src/'labels.json'))
    if frozen != expected or frozen != meta['freeze'] or not agent.model.frozen:
        raise ValueError('Freeze record or training cohort mismatch')
    labels = read(src/'labels.json')
    if len(labels) != len(agent.feedback):
        raise ValueError('Missing replay label')
    for saved,fresh in zip(labels,agent.feedback):
        for key in ('case','stroke','updates'):
            if saved[key] != fresh[key]:
                raise ValueError('Feedback sequence mismatch')
        for key in ('x','observed_residual'):
            if saved[key] is None or fresh[key] is None:
                if saved[key] is not fresh[key]:
                    raise ValueError('Lost detection mismatch')
            else:
                np.testing.assert_allclose(saved[key],fresh[key],atol=1.e-8,rtol=1.e-5)
    snapshot = agent.model.snapshot()
    with np.load(src/'weights.npz',allow_pickle=False) as z:
        if set(z.files) != snapshot.keys():
            raise ValueError('Unexpected checkpoint fields')
        for key,x in snapshot.items():
            np.testing.assert_allclose(z[key],x,atol=1.e-8,rtol=1.e-5)


def cohort(root,split,models,*,passive_agent=None):
    src = root/split
    passive = passive_agent is not None
    expected = robot.schedule(split,passive=passive)
    meta = read(src/'manifest.json')
    if (not meta.get('isaac') or expected != read(src/'schedule.json')
            or any(meta.get(k) != v for k,v in expected.items())):
        raise ValueError('Unexpected protocol, incomplete session or mismatched V46 checkpoint')
    scan = _scan(src/'scan.npz',meta['scan_sha256'])
    agent = passive_agent if passive else planner.Agent()
    if agent.passive != passive or agent.model.count or agent.feedback:
        raise ValueError('Each session requires a new learner and the specified policy')
    results = []
    for phase in robot.PHASES:
        if phase == 'test':
            agent.model.freeze()
            verify_freeze(src,agent,meta)
            if passive:
                break
        for i,layout in enumerate(robot.layouts(phase,split)):
            stem = f'{phase}-{i:03d}'
            agent.begin(phase,i)
            n,updates = episode(src,stem,models,scan,controller=agent,select_servo=servo.select)
            with np.load(src/(stem+'.npz'),allow_pickle=False) as z:
                agent.finish(z['observed'][-1])
            row = measure(src,stem,meta,phase,split,i,layout,scan,passive=passive)
            results.append(dict(**row,decisions=n,servo_frames=updates))
            print(f"Checked {split} {stem} | {n} decisions | {agent.model.count} updates",flush=True)
    verify_freeze(src,agent,meta)
    return results


def summarize(rows):
    all_actions = [a for r in rows for a in r['actions']]
    targets = [[a for a in r['actions'] if a['body'] == 0] for r in rows]
    n = np.array([len(group) for group in targets])
    estimated = [a for g in targets for a in g if a.get('camera_xyz_mm') is not None]
    info = dict(layouts=len(rows),strokes=sum(r['strokes'] for r in rows),
                decisions=sum(r['decisions'] for r in rows),servo_frames=sum(r['servo_frames'] for r in rows),
                joint=sum(r['joint'] for r in rows),breaches=sum(r['peak_mm'] > 20. for r in rows),
                choices=sum(a['choice'] for a in all_actions),changes=sum(a['changed'] for a in all_actions),
                target_actions=int(n.sum()),layouts_with_targets=int((n>0).sum()),
                camera_estimates=len(estimated),
                camera_xyz_mm=float(np.mean([a['camera_xyz_mm'] for a in estimated])) if estimated else None,
                camera_deg=float(np.mean([a['camera_deg'] for a in estimated])) if estimated else None,
                obstacle_actions=len(all_actions)-int(n.sum()),
                target_pair_contact_actions=sum(a['contact'] for g in targets for a in g))
    return dict(**info, errors=paired_errors(rows,targets,'v46','learned'))


def paired_errors(rows,targets,first,second):
    """Bootstrap complete layouts within surfaces, weighting target actions equally."""
    n = np.array([len(group) for group in targets])
    if not n.sum():
        return None
    rng = np.random.default_rng(SEED)
    splits = np.array([r['split'] for r in rows])
    ids = [np.flatnonzero(splits == split) for split in sorted(set(splits))]
    draws = np.concatenate([rng.choice(g,size=(DRAWS,len(g))) for g in ids],axis=1)
    denom = n[draws].sum(1)
    errors = {}
    for field in ('xy_mm','rotation_deg'):
        baseline_sum,updated_sum = (np.array([sum(a[model][field] for a in g) for g in targets])
                                    for model in (first,second))
        delta = baseline_sum-updated_sum
        interval = None
        if denom.min() > 0:
            interval = np.percentile(delta[draws].sum(1)/denom,[2.5,97.5]).tolist()
        errors[field] = {first:float(baseline_sum.sum()/n.sum()),
                         second:float(updated_sum.sum()/n.sum()),
                         'reduction':float(delta.sum()/n.sum()),'ci95':interval,
                         'improved_layouts':int((delta > 0.).sum())}
    return errors


def sources(root):
    return {p.relative_to(root).as_posix():digest(p) for s in robot.SPLIT
            for p in sorted((root/s).glob('*')) if p.suffix in ('.npz','.json')}


def audit(root,publish=False):
    dest = root/'scores.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    hashes = sources(root)
    if not publish:
        compare(hashes,read(dest)['sources'],'recordings')
    unique = robot.independence()
    rows = []
    models = baseline.load_models()
    baseline.warmup(models,None,gpu=False)
    try:
        for split in robot.SPLIT:
            rows.extend(cohort(root,split,models))
    finally:
        models[2]['engine'].close()
    if hashes != sources(root):
        raise RuntimeError('Recordings changed while scoring')
    summary,cohorts = {},{}
    for phase in robot.PHASES:
        data = [r for r in rows if r['phase'] == phase]
        summary[phase] = summarize(data)
        cohorts[phase] = {s:summarize([r for r in data if r['split'] == s]) for s in robot.SPLIT}
    for s in robot.SPLIT:
        updates = read(root/s/'freeze.json')['updates']
        if cohorts['explore'][s]['camera_estimates'] != updates:
            raise ValueError('Not every eligible camera label was used')
    result = dict(summary=summary,cohorts=cohorts,cases=rows,unique_layouts=unique,
                  bootstrap=DRAWS,seed=SEED,sources=hashes)
    if publish:
        save(dest,result)
    else:
        compare(result,read(dest),'V49 report')
    return summary


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    print(json.dumps(audit(args.root,args.publish),indent=2,allow_nan=False))
