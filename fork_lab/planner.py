"""V68 Franka controller with measured clearance and a bounded terminal critic."""
import numpy as np

from budget_lab import planner as budget
from passage_lab import planner as base, servo
from terminal_lab import planner as previous
from . import learn,robot
from .search import Strategy,staging
from . import rotation
from clearance_lab.probe import safe_probe

warmup = base.warmup


def load_models(path=robot.MODEL):
    models = previous.load_models(robot.TERMINAL)
    models[2].update(rotation=rotation.load(),adapted=learn.load(path),initial_budget=learn.load(robot.SEED))
    return models


def adjust(pool,scores,observed,goal,remaining,mode):
    if not np.isfinite(scores).all() or np.any((scores[:,2]<0)|(scores[:,2]>1)):
        raise ValueError('Invalid return or probability')
    budget.adjustment(pool,scores[:,:2],observed,goal,remaining,'full')
    feasible = np.array([r['feasible'] for r in pool],bool)
    center = scores[feasible,2].mean() if feasible.any() else 0.
    for row,prob in zip(pool,scores[:,2]):
        # Reduce the hand cost of a neighbor move and the correlated critic
        # shifts. A verified continuation can be better than immediate progress.
        for key,scale in (('budget_cost_m',.30),('policy_cost_delta_m',.58)):
            row['cost_m'] -= (1.-scale)*row[key]
            row[key] *= scale
        weight = .009 if remaining==2 else .005 if remaining==1 else .002
        bonus = 0. if mode=='nolearn' else -weight*np.clip(prob-center,-.5,.5)
        row.update(reach=float(prob),reach_cost_m=float(bonus),cost_m=float(row['cost_m']+bonus))


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in (*robot.BLOCKS['ablate'][2],'explore'):
        raise ValueError('Unknown policy')
    def factory(*args):
        if remaining!=2:
            models[2]['last_impulse'] = None
            return Strategy(*args)
        # Use the same material posterior as the implicit verifier.
        strategy = Strategy(*args)
        cache = models[2]
        from coupled_lab import planner as beam
        valid = [history[i] for i in cache['target_steps']]
        z,_ = beam.update(valid,inferred,models[0][0][0])
        mass,mu = beam.CENTER+z[0,0,:2]*beam.WIDTH
        cache['last_impulse'] = (float(mu),float(mass),history[-1][3])
        return strategy
    result = base.decide(observed,goal,remaining,models,inferred,mode,history,factory=factory)
    if not history and mode!='noprobe':
        result = safe_probe(result,observed,goal,inferred,models[0][0][0])
    if 'horizon' in result:
        h,cache = result['horizon'],models[2]
        previous.rerank(result,observed,goal,remaining,cache,'full',history)
        pool = h['finalists']
        if pool:
            for r in pool:
                r['unrotated'] = r['path']
                if mode!='norotation':
                    poses,delta = rotation.apply(cache['rotation'],observed,r['commands'],r['path'],
                        result['estimated_friction'],result['estimated_mass'],history[-1][3])
                    r.update(path=poses.tolist(),yaw_delta=delta.tolist())
                else:
                    r['yaw_delta'] = [0.]*len(r['path'])
            net = cache['initial_budget' if mode=='noadapt' else 'adapted']
            values = learn.infer(net,observed,history[0][0],goal,remaining,pool)
            adjust(pool,values,observed,goal,remaining,mode)
            for row in pool:
                if mode=='nolearn':
                    for key in ('budget_cost_m','policy_cost_delta_m'):
                        row['cost_m'] -= row[key]
                        row[key] = 0.
                fee = 0.
                if h['fork']:
                    mu = np.clip((result['estimated_friction']-.28)/.18,0.,1.)
                    fee = staging(row,history[0][0],goal,inferred,mu)
                row['fork_cost_m'] = fee
                row['cost_m'] += fee
        seed = [67059,remaining,*np.rint((goal+1.)*1e6).astype(int).tolist()]
        pick,prob = budget.choose(pool,mode,seed)
        h['learning'].update(mode=mode,behavior_p=prob.tolist(),prior_pick=h['selected'])
        if pick is not None:
            budget.commit(result,cache,pick,observed,goal,history)
    policy = servo.select(mode,len(history),result)
    result['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return result
