"""V96. Use perception and execution history to correct late lateral errors."""
import numpy as np

from bound_lab.planner import world_fee
from continual_lab import response
from continual_lab.planner import trajectory
from passage_lab import planner as base, servo
from . import learn,robot,spin
from .actions import Strategy

warmup = base.warmup


def load_models(path=robot.MODEL):
    models = base.load_models(robot.POLICY)
    models[2].update(spin=spin.load(robot.WORLD),endgame=learn.load(path),
                     guide=response.load(robot.TERMINAL)['full'])
    return models


def rotation(cache,pool,observed,goal,mu,mass,impulse,layout,*,forecast=None,allow_single=False):
    """Use only verified candidates. Temper orientation corrections at low confidence."""
    valid = [i for i,f in enumerate(pool) if f['feasible']]
    if not valid or (len(valid)==1 and not allow_single):
        return {}
    cmds = [pool[i]['commands'] for i in valid]
    guides = [pool[i]['path'] for i in valid]
    idx = [j for j,i in enumerate(valid) if pool[i]['body']==0]
    if idx:
        x,basis = response.features(observed,np.array([cmds[j][0] for j in idx]),
                     np.array([guides[j][0] for j in idx]),mu,mass,impulse)
        _,change = response.predict(cache['guide'],x,basis,'full')
        for j,d in zip(idx,change):
            guides[j] = trajectory(guides[j],d)
    predict = spin.forecast if forecast is None else forecast
    predicted = predict(cache['spin'],observed,cmds,guides,mu,mass,impulse,layout)
    estimates = {}
    for i,g,(path,_,radius,tail) in zip(valid,guides,predicted,strict=True):
        radius0,prob = float(radius[0]),float(tail[0])
        trust = 1./(1.+(max(radius)/20.)**2)
        edge = world_fee(dict(path=path,unrotated=g),goal)
        fee = float(np.clip(.14*trust*edge+.0015*prob,-.001,.001))
        estimates[i] = fee,radius0,prob
    return estimates


def rescore(result,observed,origin,goal,remaining,mode,cache,impulse,layout):
    h = result['horizon']
    pool,old = h['finalists'],h['selected']
    mu,mass = result['estimated_friction'],result['estimated_mass']
    value,error,returns = learn.predict(cache['endgame'],pool,observed,origin,goal,
                                         remaining,mu,mass,diagnostics=True)
    risk = {}
    if remaining<=3 and mode!='noworld':
        risk = rotation(cache,pool,observed,goal,mu,mass,impulse,layout)
    rows = []
    for j,f in enumerate(pool):
        fee,radius,prob = risk.get(j,(0.,None,None))
        fees = dict(lateral_m=0. if mode=='nolateral' else float(value[j,0]),world_m=fee,
                    learn_m=0. if mode=='nolearn' else float(value[j,1]))
        total = f['cost_m']+sum(fees.values())
        if not np.isfinite(total):
            raise ValueError('Nonfinite cost')
        rows.append(dict(total_m=total,side=f.get('side',False),radius_deg=radius,tail_prob=prob,
                         lateral_mm=None if error is None else float(error[j]),
                         return_value=None if returns is None else float(returns[j]),**fees))
        f.update(base_cost_m=f['cost_m'],cost_m=total)
    h['lateral'] = dict(prior=old,mode=mode,rows=rows)


def select(result,observed,goal,remaining,cache):
    """Commit exactly once so the stateful planner follows the executed command."""
    h = result['horizon']
    pool,old = h['finalists'],h['selected']
    pick = min((j for j,f in enumerate(pool) if f['feasible']),key=lambda j:pool[j]['cost_m'])
    chosen = pool[pick]
    if bool(chosen['body'])!=bool(pool[old]['body']):
        if chosen['body']:
            if cache['target_steps'].pop()!=5-remaining:
                raise RuntimeError('Unexpected target history')
            cache['moves'] += 1
        else:
            cache['moves'] -= 1
            cache['target_steps'].append(5-remaining)
    u = chosen['commands']
    cache['follow'] = np.array(u[1]) if len(u)>1 else None
    bend = base.reach._routes(np.array(chosen['path'][:1]),observed,goal)[0]
    route = 'move' if chosen['body'] else ('detour' if len(u)>1 and bend>.010 else 'direct')
    h.update(selected=pick,route=route,
             **{k:chosen[k] for k in ('body','q','risk','peak_mm')})
    result.update(commands=u,predicted=chosen['path'],cost_m=chosen['cost_m'],sigma_mm=chosen['sigma_mm'])


def revise(result,observed,origin,goal,remaining,mode,cache,impulse,layout):
    rescore(result,observed,origin,goal,remaining,mode,cache,impulse,layout)
    select(result,observed,goal,remaining,cache)


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in robot.BLOCKS['ablate'][2]:
        raise ValueError('Unknown lateral controller')
    # The common probe and second push leave comparable starting points
    # for the first controllability decision. No ground-truth pose is passed.
    result = base.decide(observed,goal,remaining,models,inferred,mode if len(history)>=2 else 'full',history,
                         factory=Strategy if len(history)>=2 else None)
    if history and result['commands']:
        revise(result,observed,history[0][0],goal,remaining,mode,models[2],history[-1][3],inferred)
    policy = servo.select('full',len(history),result)
    result['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return result
