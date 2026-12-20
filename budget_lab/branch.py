"""Precommitted physical fork schedule and V56 controller history."""
from copy import deepcopy

import numpy as np

from object_lab.observations import digest
from passage_lab import servo
from pose_lab.audit import read
from reach_lab import planner as reach
from terminal_lab import robot


DESIGN = {'low':((35,4),(49,4),(21,4),(25,4),(36,3),(40,3)),
          'high':((12,4),(32,3),(1,4),(0,3),(8,4),(30,3))}
MODES = ('factual','alternative')


def source(split,case):
    return robot.ROOT/'paired'/split/f'full-{case:03d}'


def schedule(split,*,design=DESIGN,lookup=source,bench=robot,version="V57"):
    cases = []
    for i,(case,push) in enumerate(design[split]):
        stem = lookup(split,case)
        k = push-1
        p = read(stem.with_suffix('.json'))['plans'][k]
        h = p['horizon']
        selected = h['selected']
        pool = h['finalists']
        opts = [j for j,r in enumerate(pool) if r['feasible'] and not r['body']
                and r['commands'][0]!=p['commands'][0] and r['peak_mm']<=20.]
        alt = min(opts,key=lambda j:pool[j]['base_cost_m'])
        if (not pool[selected]['feasible'] or pool[selected]['peak_mm']>20.
                or pool[selected]['commands']!=p['commands']):
            raise ValueError('Infeasible archive action')
        cases.append(dict(case=case,fork_index=k,push=push,selected=selected,alternative=alt,
                          order=list(MODES if i%2==0 else MODES[::-1]),
                          hashes={s:digest(stem.with_suffix('.'+s)) for s in ('json','npz')}))
    return dict(split=split,cases=cases,protocol=version,hz=240,stroke_budget=5,renders=6,
                model=digest(bench.MODEL),onset=digest(bench.ONSET),policy=digest(bench.POLICY))


def intervene(plan,mode,spec,start,goal):
    """Select an archived, screened first action. Preserve all original proposals."""
    p = deepcopy(plan)
    h = p['horizon']
    if mode not in MODES or h['selected']!=spec['selected']:
        raise ValueError('Invalid intervention')
    if mode=='alternative':
        pick = spec['alternative']
        f = h['finalists'][pick]
        if (f['body'] or not f['feasible'] or f['peak_mm']>20.
                or f['commands'][0]==p['commands'][0]):
            raise ValueError('Expected a distinct feasible target push')
        bend = reach._routes(np.array(f['path'][:1]),start,goal)[0]
        route = 'detour' if len(f['commands'])>1 and bend>.010 else 'direct'
        h.update(selected=pick,route=route,**{k:f[k] for k in ('body','q','risk','peak_mm')})
        p.update(commands=f['commands'],predicted=f['path'],cost_m=f['cost_m'],sigma_mm=f['sigma_mm'])
        policy = servo.select('full',spec['fork_index'],p)
        p['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return p


def advance(cache,p,k):
    """Reconstruct all stateful V56 fields from already executed commands."""
    if not k:
        cache.update(moves=0,target_steps=[0],follow=None)
        return
    if p['horizon']['body']:
        cache['moves']+=1
    else:
        cache['target_steps'].append(k)
    cache['follow'] = np.array(p['commands'][1]) if len(p['commands'])>1 else None


def history(cache,z,plans,k):
    events = []
    for j in range(k):
        advance(cache,plans[j],j)
        lo,hi = z['ticks'][j:j+2]
        impulse = float(np.sum(z['paddle'][lo:hi],dtype=np.float64))
        events.append((z['observed'][j],z['actions'][j],z['observed'][j+1],impulse))
    return events
