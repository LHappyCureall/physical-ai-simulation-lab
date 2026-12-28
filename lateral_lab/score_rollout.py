"""V96. Reconstruct the selected nominal prefixes and compare V90/V95 on issued suffixes."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np

from continual_lab import response
from continual_lab.planner import trajectory
from continual_lab.score_events import contact_count
from coupled_lab import planner as material
from cycle_lab import score_rollout as cycle
from cycle_lab.score_protocol import orientation_targets
from fidelity_lab.native import Verifier
from fork_lab.score_rollout import errors,prefix
from object_lab.observations import digest
from object_lab.score import save
from passage_lab import planner
from pose_lab.arm_score import BOOTSTRAP,SEED
from pose_lab.audit import read,compare
from reach_lab import residual
from reach_lab.robot import V33_WEIGHTS
from refine_lab import correct
from refine_lab.score import sources
from refine_lab.score_metrics import indices
from unified_lab.arm_score import _scan
from relay_lab import world
from . import robot,spin
from .score_protocol import DESIGN,TEST,compare_live,stability,uncertainty,verify_cases


def setup(*,bench=robot,model=spin,reference=world):
    if digest(bench.FROZEN)!=digest(model.PARENT):
        raise ValueError('Wrong reference model')
    net = model.load(bench.WORLD)
    prior = reference.load(bench.FROZEN)
    cache = planner.load_models(bench.POLICY)[2]
    cache.update(engine=Verifier(V33_WEIGHTS,workers=1),world=net,prior=prior,
                 forecast=model.forecast,reference=reference,
                 guide=response.load(bench.TERMINAL)['full'])
    return cache


def paths(plan,start,origin,goal,u,hand,layout,cache):
    h = plan['horizon']
    f = h['finalists'][h['selected']]
    shared = prefix(f['commands'],u)
    points = material._points(np.zeros((1,3,8)),np.asarray(plan['hypotheses']))[:1]
    raw,stats,_ = cache['engine'].predict(start,u[None],layout,points,reset_xy=origin[:,:2])
    prior = residual.correct(cache['residual'],start,origin,goal,u[None],raw,extended=True)
    nominal = correct.apply(cache['uniform'],start,origin,goal,u[None],prior,layout)[0,0]
    # V96 reranks queues without replacing the nominal servo path. The training
    # guide adds the same first-step response for both orientation models.
    np.testing.assert_allclose(nominal[:shared],f['path'][:shared],atol=1.e-6,rtol=0.)
    mu,mass = plan['estimated_friction'],plan['estimated_mass']
    guide = nominal
    if f['body']==0:
        x,basis = response.features(start,u[:1],nominal[:1],mu,mass,hand)
        _,change = response.predict(cache['guide'],x,basis,'full')
        guide = trajectory(nominal,change[0])
    args = start,[u],[guide],mu,mass,hand,layout
    reference = cache['reference']
    intervals = None
    if reference is world:
        before,_ = world.apply(cache['prior'],start,u,guide,mu,mass,hand,layout)
    else:
        prior_forecast = cache.get('prior_forecast',reference.forecast)
        before,_,prior_radius,prior_tail = prior_forecast(cache['prior'],*args)[0]
        intervals = prior_radius,prior_tail
    after,delta,radius,tail = cache['forecast'](cache['world'],*args)[0]
    paths = dict(before=guide,reference=before,after=after)
    if not all(np.shape(x)==(len(u),3,7) and np.isfinite(x).all() for x in paths.values()):
        raise ValueError('Nonfinite or truncated open-loop forecast')
    return paths,delta,radius,tail,intervals,dict(commanded_body=f['body'],matching_prefix=shared,solver=stats)


def trial(stem,layout,cache,expected):
    log = read(stem.with_suffix('.json'))
    if (log['split'],log['case'],log['mode'])!=expected:
        raise ValueError('Wrong control or layout')
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        ticks,hand,contact = z['ticks'],z['paddle'],z['contact']
        poses,actions,goal = z['observed'],z['actions'],z['goal']
        actual = z['state'][ticks,0,:7].astype(float)
    windows = []
    for k in range(1,len(actions)):
        impulse = float(hand[ticks[k-1]:ticks[k]].sum(dtype=float))
        current = cache
        if 'history_from' in cache:
            # Only completed actions and observations can condition an open-loop forecast.
            history = cache['history_from'](poses[:k+1],actions[:k],hand[:ticks[k]],ticks[:k+1],k)
            current = dict(cache,forecast=partial(cache['forecast'],history=history))
            if cache.get('reference_history'):
                current['prior_forecast'] = partial(cache['reference'].forecast,history=history)
        predicted,delta,radius,tail,intervals,meta = paths(log['plans'][k],poses[k],poses[0],goal,actions[k:],
                                     impulse,layout,current)
        truth = actual[k+1:]
        level = errors(cycle.level_target(predicted['before'][:,0]),truth)
        steps = []
        onsets = count = 0
        for j in range(len(truth)):
            n = contact_count(contact[ticks[k+j]:ticks[k+j+1]])
            onsets += n
            count += int(n>0)
            steps.append(dict(horizon=j+1,onsets=onsets,contact_strokes=count,
                              level_deg=float(level[j,1]),yaw_delta_rad=float(delta[j]),
                              radius_deg=float(radius[j]),tail_prob=float(tail[j])))
            if intervals is not None:
                steps[-1].update(radius_reference_deg=float(intervals[0][j]),
                                 tail_reference_prob=float(intervals[1][j]))
        for label,x in predicted.items():
            angles = errors(x[:,0],truth)
            distance = np.linalg.norm(x[:,0,:2]-truth[:,:2],axis=1)
            for step,(a,b),d in zip(steps,angles,distance,strict=True):
                step[f'yaw_{label}_deg'] = float(a)
                step[f'rotation_{label}_deg'] = float(b)
                step[f'xy_{label}_mm'] = float(1000*d)
        windows.append(dict(push=k+1,steps=steps,**meta))
    return windows


def analyze(root,block,mode,study,cache,layouts,*,compare_live=compare_live):
    cases = []
    for row in study['cases']:
        s,i = row['split'],row['case']
        windows = trial(root/block/s/f'{mode}-{i:03d}',layouts[block,s],cache,(s,i,mode))
        if len(windows)!=sum(bool(t['queue_length']) for t in row[mode]['searches']):
            raise ValueError('Wrong number of nonempty rollouts')
        cases.append(dict(split=s,case=i,windows=windows))
    draws = indices(cases)
    def group(key):
        return {label:{str(h):cycle.summary(cases,draws,h,baseline=key,**options) for h in range(1,5)}
                for label,options in [('all',{}),('repeat_contact',dict(repeated=True)),
                                      ('four_steps',dict(complete=True))]}
    records = [w for r in cases for w in r['windows']]
    solver = {k:sum(w['solver'][k] for w in records) for k in ('ticks','fallback','unconverged')}
    common = {str(j):sum(w['matching_prefix']>=j for w in records) for j in range(1,5)}
    return dict(**group('before'),reference=group('reference'),cases=cases,solver=solver,
                online_estimates=compare_live(study,mode,cases),
                uncertainty=uncertainty(cases),matching_prefix=common)


def audit(root,publish=False):
    root = Path(root)
    target = root/'rollout.json'
    if publish and target.exists():
        raise FileExistsError(target)
    archive = read(root/'scores/sources.json')
    compare(sources(root),archive,'Recordings')
    result = dict(weights=digest(robot.WORLD),v90=digest(robot.FROZEN),
                  guide=digest(robot.TERMINAL),bootstrap=BOOTSTRAP,seed=SEED)
    cache = setup()
    try:
        layouts = {}
        for block in TEST:
            study = read(root/'scores'/f'{block}.json')
            verify_cases(study,block)
            families,_,modes = DESIGN[block]
            for s in families:
                folder = root/block/s
                meta = read(folder/'manifest.json')
                if meta['world_sha256']!=result['weights'] or meta['frozen_sha256']!=result['v90']:
                    raise ValueError('Wrong V95 checkpoint')
                layouts[block,s] = _scan(folder/'scan.npz',meta['scan_sha256'])[2]
            result[block] = {m:analyze(root,block,m,study,cache,layouts) for m in modes if m!='v46'}
    finally:
        cache['engine'].close()
    primary = result['paired']['full']
    compare(primary['all']['4'],primary['four_steps']['4'],'Four-step population')
    result['targets'] = orientation_targets(primary['all']['4'])
    compare(sources(root),archive,'Recordings after forecast')
    if publish:
        save(target,result)
    else:
        compare(result,read(target),'Forecasts')
    print(result['targets'],stability(primary))
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
