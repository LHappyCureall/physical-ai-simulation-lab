"""V56 live controller. Learned response and onset risk act before selection."""
import numpy as np

from continual_lab import response, robot as v51
from continual_lab.planner import trajectory
from passage_lab import planner as base, servo
from reach_lab import planner as reach
from . import onset, robot
from .backward import Terminal

warmup = base.warmup


def load_models(path=robot.MODEL):
    models = base.load_models(robot.POLICY)
    models[2].update(continual=response.load(path)['full'],frozen=response.load(v51.MODEL)['full'],
                     onset=onset.load(robot.ONSET))
    return models


def rerank(plan,observed,goal,remaining,cache,mode,history):
    h = plan['horizon']
    pool,old = h['finalists'],h['selected']
    log = h['learning'] = dict(mode=mode,before=old,reranked=False,changed=False,
                               joint=remaining==2 and mode!='noback')
    for r in pool:
        r.update(base_cost_m=r['cost_m'],base_pose=r['path'][0],onset_cost_m=0.,
                 event_p=[0.,0.,0.],correction=[0.,0.,0.])
    rows = [r for r in pool if r['body']==0]
    if rows:
        x,basis = response.features(observed,np.array([r['commands'][0] for r in rows]),
            np.array([r['base_pose'] for r in rows]),plan['estimated_friction'],
            plan['estimated_mass'],history[-1][3])
        net = cache['frozen' if mode=='noupdate' else 'continual']
        events = onset.predict(cache['onset']['uniform' if mode=='uniform' else 'balanced'],x)
        _,change = response.predict(net,x,basis,'full')
        for i,r in enumerate(rows):
            path = trajectory(r['path'],change[i])
            prior = np.linalg.norm(np.array(r['path'][-1][0][:2])-goal)
            miss = np.linalg.norm(path[-1,0,:2]-goal)
            # Continuous gain for entering the last 10 mm. The response can
            # change preference but never alter the five-lane physical veto.
            delta = np.clip((.012-miss)/.006,0.,1.)-np.clip((.012-prior)/.006,0.,1.)
            gain = (.92 if remaining<=2 else .55)*(miss-prior)-.007*delta
            # Only penalize onset on the executed prefix, not a future suffix.
            peak = np.max(np.asarray(r['raw_peaks_mm'])[:,0])
            pressure = np.clip((peak-6.)/12.,0.,1.)
            risk = (.001+.006*pressure)*(events[i,2]+.38*events[i,1])
            if mode=='noonset':
                risk = 0.
            r.update(path=path.tolist(),cost_m=float(r['base_cost_m']+gain+risk),
                     event_p=events[i].tolist(),onset_cost_m=float(risk),correction=change[i].tolist())
    if old is None:
        return
    pick = min((j for j,r in enumerate(pool) if r['feasible']),key=lambda j:pool[j]['cost_m'])
    row = pool[pick]
    log.update(reranked=pick!=old,changed=row['commands'][0]!=pool[old]['commands'][0])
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
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in robot.BLOCKS['ablate'][2]:
        raise ValueError('Unknown V56 mode')
    factory = Terminal if remaining<=2 and mode!='noback' else None
    result = base.decide(observed,goal,remaining,models,inferred,'full',history,factory=factory)
    if 'horizon' in result:
        rerank(result,observed,goal,remaining,models[2],mode,history)
    policy = servo.select(mode,len(history),result)
    result['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return result
