"""V80. Risk-aware MPC with a learned post-contact displacement limit."""
import numpy as np

from budget_lab import planner as budget
from passage_lab import planner as base, servo
from terminal_lab import planner as previous
from stage_lab.planner import adjust
from stage_lab import backward as stage
from reach_lab import contact
from clearance_lab.probe import safe_probe
from . import learn,robot,world,backward
from .search import Strategy,initialize

warmup = base.warmup


def load_models(path=robot.MODEL):
    models = previous.load_models(robot.TERMINAL)
    models[2].update(world=world.load(),adapted=learn.load(path),initial_budget=learn.load(robot.SEED),
                     drive=backward.load())
    initialize(models[2])
    return models


def guard(row,clearance):
    """Charge descent proximity, upper-tail peak drift and spread on the first action."""
    peaks = np.asarray(row['raw_peaks_mm'])[:,0]
    tail = np.sort(peaks)[-2:].mean()
    risk = (.95*max(0.,.010-clearance)+.00085*max(0.,tail-14.)
            +.00023*max(0.,row['sigma_mm']-3.))
    return float(min(risk,.025))


def travel_fee(row,observed,goal,limit,residual,remaining):
    """Prefer a robust finish over spending a push on an unreachable handoff."""
    d = float(np.linalg.norm(observed[0,:2]-goal))
    miss = float(np.linalg.norm(np.asarray(row['path'][0][0][:2])-goal))
    final = float(np.linalg.norm(np.asarray(row['path'][-1][0][:2])-goal))
    if remaining==1:
        charge = .29*miss-.010*np.clip((.0115-miss)/.004,0.,1.)
    elif miss<=.009:
        charge = -.009
    else:
        charge = .83*max(residual-.007,0.)+.13*(miss-d)
        if remaining==2:
            charge += .29*max(miss-.026,0.)
            credible = len(row['path'])>1 and final<=.009 and residual<=.010
            if row['body'] and not credible:
                charge += .017
            if credible:
                charge -= .007
        elif remaining==3:
            charge += .18*max(miss-.048,0.)
            if row['body'] and (limit<.45*miss or final>miss-.005):
                charge += .008
        else:
            charge *= .5
    return float(np.clip(charge,-.030,.030))


def rank(pool,cache,observed,origin,goal,remaining,mode,mu,mass,impulse,inferred):
    """Rerank the same verified pool. No successor observations enter this function."""
    if not pool:
        return
    for r in pool:
        r.update(unrotated=r['path'],yaw_delta=[0.]*len(r['path']))
    if mode not in ('noworld','bare'):
        corrected = world.batch(cache['world'],observed,[r['commands'] for r in pool],
                        [r['path'] for r in pool],mu,mass,impulse,inferred)
        for r,(path,delta) in zip(pool,corrected):
            r.update(path=path.tolist(),yaw_delta=delta.tolist())
    values = learn.infer(cache['adapted'],observed,origin,goal,remaining,pool)
    adjust(pool,values,observed,goal,remaining,mode)
    starts = np.array([r['commands'][0][:2] for r in pool])
    gaps = backward.margins(contact.frame(observed,inferred),starts)
    memo = {}
    for row,gap in zip(pool,gaps):
        if mode=='nolearn':
            for key in ('budget_cost_m','policy_cost_delta_m'):
                row['cost_m'] -= row[key]
                row[key] = 0.
        before,after = [np.linalg.norm(np.asarray(row[key][-1][0][:2])-goal)
                        for key in ('unrotated','path')]
        hit = lambda d: np.clip((.012-d)/.005,0.,1.)
        fee = float(np.clip(.66*(after-before)+.005*(hit(before)-hit(after)),-.025,.025))
        pose = np.asarray(row['path'][0])
        key = pose.tobytes()
        if key not in memo:
            memo[key] = backward.evaluate(cache['drive'],pose,goal,inferred,mu,mass,remaining) if (
                mode not in ('noreach','bare') and remaining in (2,3)) else (0.,float(np.linalg.norm(pose[0,:2]-goal)))
        limit,residual = memo[key]
        lanes,charge = (stage.charge(row,origin,goal,inferred,remaining) if remaining in (2,3) else (0,0.))
        drive = 0. if mode in ('noreach','bare') else travel_fee(row,observed,goal,limit,residual,remaining)
        risk = 0. if mode=='norisk' else guard(row,gap)
        row.update(world_cost_m=fee,fork_cost_m=0.,lanes=lanes,stage_cost_m=charge,
                   clearance_mm=float(gap*1000),capacity_mm=limit*1000,residual_mm=residual*1000,
                   drive_cost_m=drive,guard_cost_m=risk,cost_m=float(row['cost_m']+fee+charge+drive+risk))


def counterfactual(pool,cache,observed,origin,goal,remaining,mode,mu,mass,impulse,inferred):
    """Undo V60 scaling to recover the input to rank, leaving the executed log intact."""
    restored = []
    for row in pool:
        onset = row['onset_cost_m']/.45
        raw = row['base_cost_m']+row['pose_cost_m']/.70+onset
        restored.append(dict(row,cost_m=raw,onset_cost_m=onset,path=row['unrotated']))
    rank(restored,cache,observed,origin,goal,remaining,mode,mu,mass,impulse,inferred)
    return restored


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in (*robot.BLOCKS['ablate'][2],'explore'):
        raise ValueError('Unknown policy')
    result = base.decide(observed,goal,remaining,models,inferred,mode,history,factory=Strategy)
    if not history:
        result = safe_probe(result,observed,goal,inferred,models[0][0][0])
    if 'horizon' in result:
        h,cache = result['horizon'],models[2]
        previous.rerank(result,observed,goal,remaining,cache,'full',history)
        pool = h['finalists']
        rank(pool,cache,observed,history[0][0],goal,remaining,mode,result['estimated_friction'],
             result['estimated_mass'],history[-1][3],inferred)
        seed = [79059,remaining,*np.rint((goal+1.)*1e6).astype(int).tolist()]
        pick,prob = budget.choose(pool,mode,seed)
        h['learning'].update(mode=mode,behavior_p=prob.tolist(),prior_pick=h['selected'])
        if pick is not None:
            budget.commit(result,cache,pick,observed,goal,history)
    policy = servo.select(mode,len(history),result)
    result['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return result
