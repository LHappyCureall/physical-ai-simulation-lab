"""V122. Select contrasting verified early actions on V120 training starts only."""
from copy import deepcopy
from functools import partial

import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from finale_lab import planner,robot,servo,spin
from rescue_lab.planner import risk,warning

MODES = ('stay','swap')


def contrast(plan):
    h = plan['horizon']
    first = np.array(plan['commands'][0][:4])
    base = h['finalists'][h['selected']]
    opts = []
    for j,f in enumerate(h['finalists']):
        if not f['feasible']:
            continue
        delta = 1000*np.abs(first-f['commands'][0][:4]).max()
        if delta<4.:
            continue
        # Prefer a different predicted state, spare clearance and a feasible continuation.
        mm = np.linalg.norm(np.array(base['path'][0])[:,:2]-np.array(f['path'][0])[:,:2],axis=1)*1000.
        score = mm.max()+.25*min(delta,40.)+.7*(base['peak_mm']-f['peak_mm'])
        score -= .25*max(0.,1000*(f['cost_m']-base['cost_m']))
        opts.append((float(score),j))
    return max(opts) if opts else None


def schedule(split):
    """One fork per historical layout. Prefer failed episodes and the earliest risky contact."""
    rows = []
    for i in range(22):
        stem = robot.ROOT/'paired'/split/f'full-{i:03d}'
        path = stem.with_suffix('.json')
        record = read(path)
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
            x = z['state'].astype(float)
            drift = np.linalg.norm(x[:,1:,:2]-x[0,1:,:2],axis=-1).max(1)*1000.
            miss = 1000.*np.linalg.norm(x[-1,0,:2]-z['goal'])
            ticks = z['ticks']
        options = []
        for k in range(1,min(3,len(record['actions']))):
            if drift[:ticks[k]+1].max()>20.:
                continue
            pair = contrast(record['plans'][k])
            if pair is None:
                continue
            score,j = pair
            hazard = drift[ticks[k]:ticks[k+1]+1].max()
            options.append((hazard>20.,score+.35*hazard,k,j))
        if options:
            breach,score,k,j = max(options)
            rows.append(((breach,miss>10. or drift.max()>20.,score,-i),
                         (i,j,digest(path),record['plans'][:k+1])))
    return [entry for _,entry in sorted(rows,reverse=True)[:10]]


class Replay:
    load_models = staticmethod(planner.load_models)
    warmup = staticmethod(planner.warmup)

    def __init__(self,rows):
        self.rows = rows
        self.count = 0

    def plan(self,state,goal,remaining,models,layout,mode,history):
        k = len(history)
        cache = models[2]
        if not k:
            if MODES[self.count%2]!=mode:
                raise ValueError('Unexpected branch order')
            self.active = self.rows[self.count//2]
            self.count += 1
            cache.update(follow=None,moves=0,target_steps=[0],spin=cache['transfer'],cautious=False)
        if k>=len(self.active[3]):
            return planner.plan(state,goal,remaining,models,layout,'full',history)
        source,alt,_,prefix = self.active
        result = deepcopy(prefix[k])
        result['branch'] = dict(source=source,alternative=alt,historical_ms=result.pop('planning_ms'))
        if k:
            h = result['horizon']
            if k==len(prefix)-1 and mode=='swap':
                item = h['finalists'][alt]
                h.update(selected=alt,**{key:item[key] for key in ('body','q','risk','peak_mm')})
                bend = planner.base.reach._routes(np.array(item['path'][:1]),state,goal)[0]
                h['route'] = ('move' if h['body'] else 'detour'
                              if len(item['commands'])>1 and bend>.010 else 'direct')
                h['vector']['selected'] = item['generated']
                h['reserve']['selected'] = item['early']
                result.update(commands=item['commands'],predicted=item['path'],
                              cost_m=item['cost_m'],sigma_mm=item['sigma_mm'])
                h['warning'] = warning(result,state,goal,models,layout,history,
                                       partial(spin.forecast,history=history))
            if h['body']:
                cache['moves'] += 1
            else:
                cache['target_steps'].append(k)
            cache['follow'] = np.array(result['commands'][1]) if len(result['commands'])>1 else None
            cache['cautious'] = risk(result)
            result['requested_hz'] = servo.frequency(servo.select('full',k,result))
        return result
