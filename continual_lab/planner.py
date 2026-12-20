"""V52 receding-horizon control. Rescore verified V46 paths before executing a stroke."""
import numpy as np

from passage_lab import planner as base,servo
from reach_lab import planner as reach,residual
from . import response
from .robot import MODEL,POLICY

warmup = base.warmup


def load_models(path=MODEL):
    params = response.load(path)
    models = base.load_models(POLICY)
    models[2]['continual'] = params
    return models


def trajectory(raw,change):
    """Carry the first-step innovation along the nominal rigid path, in world coordinates."""
    path = np.array(raw,float)
    offsets = path[:,0,:2]-path[0,0,:2]
    c,s = np.cos(change[2]),np.sin(change[2])
    translated = np.tile(change,(len(path),1))
    translated[:,:2] += offsets@np.array([[c-1.,s],[-s,c-1.]])
    path[:,0] = residual.apply(path[:,0],translated)
    return path


def rerank(plan,observed,goal,remaining,cache,mode,history):
    h = plan['horizon']
    pool,old = h['finalists'],h['selected']
    log = h['learning'] = dict(mode=mode,before=old,reranked=False,changed=False)
    rows = [r for r in pool if r['body']==0]
    for r in pool:
        r.update(base_cost_m=r['cost_m'],base_pose=r['path'][0],
                 event_p=[0.,0.,0.],correction=[0.,0.,0.])
    if rows:
        inputs = np.array([r['commands'][0] for r in rows])
        x,basis = response.features(observed,inputs,np.array([r['base_pose'] for r in rows]),
                                    plan['estimated_friction'],plan['estimated_mass'],history[-1][3])
        net = cache['continual']['noreplay' if mode=='noreplay' else 'full']
        events,change = response.predict(net,x,basis,mode)
        for i,r in enumerate(rows):
            path = trajectory(r['path'],change[i])
            prior = np.linalg.norm(np.array(r['path'][-1][0][:2])-goal)
            terminal = np.linalg.norm(path[-1,0,:2]-goal)
            immediate = np.linalg.norm(path[0,0,:2]-goal)
            # The learned forecast revalues the nominal lane. Keep every physical
            # hypothesis and its original whole-path neighbor veto unchanged.
            hit_delta = np.clip((.012-terminal)/.005,0.,1.)-np.clip((.012-prior)/.005,0.,1.)
            cost = .90*(terminal-prior)-.010*hit_delta
            if remaining>1:
                # Center the progress term so moving an obstacle does not get a
                # free bonus when the target is still far from the goal.
                cost += .17*(min(immediate,.070)-min(.045,np.linalg.norm(goal-observed[0,:2])))
            else:
                cost += .26*immediate
            cost += .0018*events[i,2]*np.clip((r['peak_mm']-12.)/8.,0.,1.)
            r.update(cost_m=float(r['base_cost_m']+cost),event_p=events[i].tolist(),
                     correction=change[i].tolist(),path=path.tolist())
    if old is None:
        return
    pick = min((j for j,r in enumerate(pool) if r['feasible']),key=lambda j:pool[j]['cost_m'])
    row = pool[pick]
    log.update(reranked=pick!=old,changed=row['commands'][0]!=pool[old]['commands'][0])
    # Rebuild the property-inference and warm-start state for the executed command.
    if bool(pool[old]['body'])!=bool(row['body']):
        if row['body']:
            if cache['target_steps'].pop()!=len(history):
                raise RuntimeError('Unexpected property history')
            cache['moves'] += 1
        else:
            cache['moves'] -= 1
            cache['target_steps'].append(len(history))
    u = row['commands']
    cache['follow'] = np.array(u[1]) if len(u)>1 else None
    bend = reach._routes(np.array(row['path'][:1]),observed,goal)[0]
    route = 'move' if row['body'] else ('detour' if len(u)>1 and bend>.010 else 'direct')
    h.update(selected=pick,route=route,**{k:row[k] for k in ('body','q','risk','peak_mm')})
    plan.update(commands=u,predicted=row['path'],cost_m=row['cost_m'],sigma_mm=row['sigma_mm'])


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode not in ('v46','full','noevent','norotation','noreplay'):
        raise ValueError('Unexpected controller')
    result = base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode!='v46' and 'horizon' in result:
        rerank(result,observed,goal,remaining,models[2],mode,history)
        policy = servo.select(mode,len(history),result)
        result['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return result
