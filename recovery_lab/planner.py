"""V88. Rank verified trajectories by measured early risk and late recovery value."""
import numpy as np

from bound_lab import backward, planner as prior
from budget_lab import planner as budget
from passage_lab import planner as base, servo
from terminal_lab import planner as previous
from clearance_lab.probe import safe_probe
from . import robot, safety, world, learn
from .search import Strategy,initialize

warmup = base.warmup


def load_models(path=robot.MODEL):
    models = previous.load_models(robot.TERMINAL)
    models[2].update(world=world.load(),adapted=learn.load(path),initial_budget=learn.load(robot.SEED),
                     drive=backward.load(),safety=safety.load())
    initialize(models[2])
    return models


def recover(row,observed,goal,remaining):
    """Price a failed handoff, preserving moves with credible continuations."""
    error = np.linalg.norm(observed[0,:2]-goal)
    pose = np.asarray(row['path'][0])
    miss = np.linalg.norm(pose[0,:2]-goal)
    advance = error-miss
    # A verified hit takes precedence. An idle stroke is especially expensive
    # if there is only one opportunity to regain access.
    hit = np.clip((.011-miss)/.004,0.,1.)
    value = -.007*hit-.20*np.clip(advance,-.015,.030)
    if remaining in (2,3) and miss>.010:
        value += .55*min(.015,max(0.,row['residual_mm']*.001-.010))
        if row['capacity_mm']<2. and not row['body']:
            value += .005
        if row['body'] and np.linalg.norm(np.array(row['path'][-1][0][:2])-goal)>.010:
            value += .006
    if remaining==1:
        value += .16*max(miss-.010,0.)
    return float(np.clip(value,-.020,.020))


def rank(pool,cache,observed,origin,goal,remaining,mode,mu,mass,impulse,inferred):
    if not pool:
        return
    # V86 has the same batched input/output contract as its frozen predecessor.
    prior.rank(pool,cache,observed,origin,goal,remaining,mode,mu,mass,impulse,inferred)
    prob = safety.predict(cache['safety'],pool,observed,origin,goal,mu,mass)
    for row,p in zip(pool,prob):
        early = 0.
        if remaining==4 and mode!='nosafe':
            # Continuous reserve cost, steeper above the calibration threshold.
            early = min(.030,.030*p+.055*max(0.,p-safety.THRESHOLD))
        late = 0. if remaining==4 or mode=='norecover' else recover(row,observed,goal,remaining)
        row.update(hazard=float(p),safety_cost_m=float(early),recovery_cost_m=late,
                   cost_m=float(row['cost_m']+early+late))


def counterfactual(pool,cache,observed,origin,goal,remaining,mode,mu,mass,impulse,inferred):
    items = []
    for r in pool:
        onset = r['onset_cost_m']/.45
        items.append(dict(r,cost_m=r['base_cost_m']+r['pose_cost_m']/.70+onset,
                          onset_cost_m=onset,path=r['unrotated']))
    rank(items,cache,observed,origin,goal,remaining,mode,mu,mass,impulse,inferred)
    return items


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in robot.BLOCKS['ablate'][2]:
        raise ValueError('Unknown recovery policy')
    result = base.decide(observed,goal,remaining,models,inferred,mode,history,factory=Strategy)
    if not history:
        result = safe_probe(result,observed,goal,inferred,models[0][0][0])
    if 'horizon' in result:
        h,cache = result['horizon'],models[2]
        previous.rerank(result,observed,goal,remaining,cache,'full',history)
        pool = h['finalists']
        rank(pool,cache,observed,history[0][0],goal,remaining,mode,result['estimated_friction'],
             result['estimated_mass'],history[-1][3],inferred)
        pick,prob = budget.choose(pool,mode,[88059,remaining])
        h['learning'].update(mode=mode,behavior_p=prob.tolist(),prior_pick=h['selected'])
        if pick is not None:
            budget.commit(result,cache,pick,observed,goal,history)
    policy = servo.select(mode,len(history),result)
    result['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return result
