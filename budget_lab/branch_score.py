"""Audit V57 snapshot forks and replay V56 continuations from camera and hand signals."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from horizon_lab.score_metrics import measurements
from object_lab.arm_score import _hand_impulses,_physical_readback
from object_lab.observations import digest
from object_lab.score import save
from passage_lab import servo
from pose_lab.arm_score import _evidence,_pose_error
from pose_lab.audit import compare,read
from reach_lab import contact
from refine_lab.replay import episode
from terminal_lab import planner,robot
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from . import branch


ROOT = robot.ROOT.parent/'budget'/'branches'


def delta(x,y):
    """Maximum discrepancy across all three bodies, with quaternion sign invariance."""
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Missing fork measurement')
    d = _pose_error(x,y)
    return dict(mm=float(d[:,0].max()),degrees=float(d[:,1].max()))


def legal(cmd,body,observed,shapes):
    order = np.arange(3)
    order[[0,body]] = order[[body,0]]
    frame = contact.frame(observed[order],tuple(shapes[i] for i in order))
    if not contact.screen(frame,cmd[None])[0]:
        raise ValueError('First action fails geometric screen')


class Replay:
    """Reconstruct the proposal on its archival frame and control on fresh observations."""
    def __init__(self,spec,archive,scan,*,planner=planner,branch=branch):
        self.planner,self.branch = planner,branch
        self.spec = spec
        k = spec['fork_index']
        self.original = estimate(archive['rgb'][k],archive['depth'][k],*scan,tabletop=True)
        np.testing.assert_allclose(self.original,archive['observed'][k],rtol=0.,atol=1.e-6)

    def plan(self,pose,goal,remaining,models,layout,mode,history):
        planner,branch = self.planner,self.branch
        k,j = self.spec['fork_index'],len(history)
        if j>=k:
            # The previous push ended on the original observation. The first
            # new action starts on the fresh RGB-D frame at the same tick.
            a,b,_,impulse = history[k-1]
            history[k-1] = a,b,self.original,impulse
        if j!=k:
            return planner.plan(pose,goal,remaining,models,layout,'full',history)
        cache = models[2]
        prior = deepcopy({key:cache[key] for key in ('moves','target_steps','follow')})
        p = planner.plan(self.original,goal,remaining,models,layout,'full',history)
        if p['horizon']['selected']!=self.spec['selected']:
            raise ValueError('Different original choice')
        cache.update(prior)
        choice = branch.intervene(p,mode,self.spec,self.original,goal)
        branch.advance(cache,choice,k)
        return choice


def verify_prefix(src,z,k,log):
    t = int(src['ticks'][k])
    for key in ('ticks','actions','observed','depth','rgb','phase','state','tcp','q','paddle','contact'):
        n = k+1 if key=='ticks' else k if key in ('actions','observed','depth','rgb') else t
        np.testing.assert_array_equal(src[key][:n],z[key][:n])
    for name in ('ticks','rgb','depth','pose','delta'):
        key = 'servo_'+name
        original = src[key][src['servo_ticks']<t]
        restored = z[key][z['servo_ticks']<t]
        # Either recording may have no servo frames at all. Its empty list has
        # shape (0,) even when the other recording has images after the fork.
        if not len(original) and not len(restored):
            if ((src[key].shape==(0,) and not len(src['servo_ticks'])) or
                    (z[key].shape==(0,) and not len(z['servo_ticks']))):
                continue
        np.testing.assert_array_equal(original,restored)
    np.testing.assert_allclose(z['q'][t],src['q'][t],rtol=0.,atol=2.e-6)
    np.testing.assert_allclose(log['fork_velocity'],240.*(src['q'][t]-src['q'][t-1]),atol=1.e-5)
    body = delta(src['state'][t,:,:7],z['state'][t,:,:7])
    if body['mm']>.002 or body['degrees']>.001:
        raise ValueError('Restored body pose moved')
    np.testing.assert_allclose(z['state'][t,:,7:],src['state'][t,:,7:],rtol=0.,atol=1.e-5)
    tip = float(1000*np.linalg.norm(z['tcp'][t]-src['tcp'][t]))
    if tip>.15:
        raise ValueError('TCP restart mismatch')
    return dict(bodies=body,tool_mm=tip,vision=delta(src['observed'][k],z['observed'][k]))


def run_one(folder,spec,mode,src,orig,meta,scan,models,*,branch=branch,robot=robot,planner=planner):
    split,case,k = meta['split'],spec['case'],spec['fork_index']
    stem = f'{mode}-{case:03d}'
    log = read(folder/(stem+'.json'))
    with np.load(folder/(stem+'.npz'),allow_pickle=False) as data:
        z = dict(data)
    if ([log[f] for f in ('split','case','mode','fork_index')]!=[split,case,mode,k]
            or not k<len(z['actions'])<=5 or log['plans'][:k]!=orig['plans'][:k]):
        raise ValueError('Fork identity or prefix changed')
    restored = verify_prefix(src,z,k,log)
    _evidence(z,log)
    initial,goal,props = robot.protocol('paired')[2](split)[case]
    _physical_readback(meta,log['properties'],props)
    np.testing.assert_array_equal(z['initial'],initial)
    np.testing.assert_array_equal(z['goal'],goal)
    np.testing.assert_array_equal(log['planner_ticks'],z['ticks'][:len(log['plans'])])
    np.testing.assert_allclose(_hand_impulses(z['ticks'],z['paddle']),log['hand_impulse_Ns'],atol=1.e-9)
    intervention = log['plans'][k]
    expected = branch.intervene(orig['plans'][k],mode,spec,src['observed'][k],goal)
    expected['planning_ms'] = intervention['planning_ms']
    if intervention!=expected:
        raise ValueError('Wrong command or sensor reference')
    for frame in (src['observed'][k],z['observed'][k]):
        legal(z['actions'][k],intervention['horizon']['body'],frame,scan[2])
    controller = Replay(spec,src,scan,planner=planner,branch=branch)
    n,frames = episode(folder,stem,models,scan,controller=controller,select_servo=servo.select)
    t = int(z['ticks'][k])
    physical,strokes = measurements(z)
    past = int(np.count_nonzero(z['servo_ticks']<t))
    summary = dict(restore=restored,live_strokes=len(strokes)-k,live_ticks=int(z['ticks'][-1])-t,
                   live_servo_frames=frames-past,replans=n-k-1,stop=log['status'],
                   immediate_mm=strokes[k]['miss_mm'],immediate_peak_mm=strokes[k]['peak_mm'],
                   final_mm=physical['final_mm'],peak_mm=physical['peak_mm'],joint=physical['success'])
    if mode=='factual':
        end = int(src['ticks'][k+1])
        np.testing.assert_array_equal(z['ticks'][k+1],end)
        summary['repeat_first'] = delta(z['state'][end,:,:7],src['state'][end,:,:7])
        summary['repeat_final'] = delta(z['state'][-1,:,:7],src['state'][-1,:,:7])
    return summary,z


def pair(folder,spec,meta,scan,models,archive_hashes,**context):
    branch,robot = context["branch"],context["robot"]
    split,case,k = meta['split'],spec['case'],spec['fork_index']
    stem = branch.source(split,case)
    for ext,value in spec['hashes'].items():
        if archive_hashes[stem.with_suffix('.'+ext).relative_to(robot.ROOT).as_posix()]!=value:
            raise ValueError('Unverified fork source')
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as d:
        src = dict(d)
    orig = read(stem.with_suffix('.json'))
    archived = measurements(src)[0]
    if archived['success'] or archived['peak_mm']>20.:
        raise ValueError('Expected a placement failure with safe historical drift')
    pool = orig['plans'][k]['horizon']['finalists']
    no_onset = min([j for j,p in enumerate(pool) if p['feasible']],
                   key=lambda j:pool[j]['cost_m']-pool[j]['onset_cost_m'])
    result = dict(split=split,case=case,push=k+1,archived_mm=archived['final_mm'],
                  no_onset_matches_alternative=no_onset==spec['alternative'],
                  original_body=pool[spec['selected']]['body'])
    states = []
    for mode in branch.MODES:
        result[mode],z = run_one(folder,spec,mode,src,orig,meta,scan,models,**context)
        states.append(z)
    t = int(src['ticks'][k])
    a,b = states
    for key in ('state','q'):
        np.testing.assert_array_equal(a[key][t],b[key][t])
    result['pair_tool_mm'] = float(1000.*np.linalg.norm(a['tcp'][t]-b['tcp'][t]))
    if result['pair_tool_mm']>.001:
        raise ValueError('Tool registration differs by over one micrometer')
    result['vision_delta'] = delta(a['observed'][k],b['observed'][k])
    result['immediate_gain_mm'] = result['factual']['immediate_mm']-result['alternative']['immediate_mm']
    result['final_gain_mm'] = result['factual']['final_mm']-result['alternative']['final_mm']
    print(f"{split} {case:03d} checked",flush=True)
    return result


def summary(cases):
    both = [r[m] for r in cases for m in branch.MODES]
    out = dict(pairs=len(cases),closer=sum(r['final_gain_mm']>0. for r in cases),
               immediate_closer=sum(r['immediate_gain_mm']>0. for r in cases),
               mean_gain_mm=float(np.mean([r['final_gain_mm'] for r in cases])),
               median_gain_mm=float(np.median([r['final_gain_mm'] for r in cases])),
               max_pair_vision_mm=max(r['vision_delta']['mm'] for r in cases),
               max_pair_vision_deg=max(r['vision_delta']['degrees'] for r in cases),
               max_pair_tool_mm=max(r['pair_tool_mm'] for r in cases),
               max_tool_mm=max(r['restore']['tool_mm'] for r in both),
               repeat_first_mm=max(r['factual']['repeat_first']['mm'] for r in cases),
               repeat_final_mm=max(r['factual']['repeat_final']['mm'] for r in cases))
    for name in ('live_strokes','live_ticks','live_servo_frames','replans'):
        out[name] = sum(r[name] for r in both)
    for mode in branch.MODES:
        out[mode] = dict(success=sum(r[mode]['joint'] for r in cases),
                         breaches=sum(r[mode]['peak_mm']>20. for r in cases),
                         mean_final_mm=float(np.mean([r[mode]['final_mm'] for r in cases])))
    return out


def audit(root,publish=False,*,branch=branch,robot=robot,planner=planner):
    path = root/'scores.json'
    if publish and path.exists():
        raise FileExistsError(path)
    files = {p.relative_to(root).as_posix():digest(p) for s in branch.DESIGN for p in sorted((root/s).glob('*'))
             if p.suffix in ('.json','.npz')}
    if not publish and files!=read(path)['sources']:
        raise ValueError('Changed capture')
    archive = read(robot.ROOT/'scores/sources.json')
    models = planner.load_models()
    planner.warmup(models,None,gpu=False)
    cases = []
    try:
        for s in branch.DESIGN:
            folder = root/s
            meta = read(folder/'manifest.json')
            spec = branch.schedule(s)
            if (any(meta.get(k)!=v for k,v in spec.items()) or spec!=read(folder/'schedule.json')
                    or not meta.get('isaac')):
                raise ValueError('Changed schedule')
            scan = _scan(folder/'scan.npz',meta['scan_sha256'])
            for item in meta['cases']:
                cases.append(pair(folder,item,meta,scan,models,archive,
                                  robot=robot,branch=branch,planner=planner))
    finally:
        models[2]['engine'].close()
    result = dict(cases=cases,summary=summary(cases),sources=files)
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'Physical fork results')
    return result['summary']


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path,nargs='?',default=ROOT)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    print(json.dumps(audit(args.root,args.publish),indent=2))
