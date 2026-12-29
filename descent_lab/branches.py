"""V126. Search verified V124 alternatives with different hazard and return forecasts."""
from copy import deepcopy
from functools import partial

import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from guard_lab import planner,robot,servo,spin
from finale_lab.tip import inclination
from rescue_lab.planner import risk,warning

MODES = ('stay','swap')


COUNT = 6


def contrast(plan):
    """Select a distinct admissible stroke, using predictions alone for alternatives."""
    h = plan['horizon']
    base = h['finalists'][h['selected']]
    a = base['early124']
    first = np.asarray(plan['commands'][0][:4])
    if not base['feasible'] or not np.array_equal(first,base['commands'][0][:4]):
        raise ValueError('Invalid executed command')
    opts = []
    for j,f in enumerate(h['finalists']):
        if not f['feasible']:
            continue
        delta = 1000*np.abs(first-f['commands'][0][:4]).max()
        if delta<4.:
            continue
        b = f['early124']
        dist = np.linalg.norm(np.array(base['path'][0])[:,:2]-np.array(f['path'][0])[:,:2],axis=1)
        score = 1000.*dist.max()+.25*min(delta,40.)+.7*(a['peak_mm']-b['peak_mm'])
        score += 25.*(a['breach']-b['breach'])+6.*abs(a['return_value']-b['return_value'])
        score += 8.*(base['finish120']['tip']-f['finish120']['tip'])
        score -= .25*max(0.,1000*(f['cost_m']-base['cost_m']))
        opts.append((float(score),j))
    return max(opts) if opts else None


def schedule(split):
    """Prioritize a past tip, then a breach, then other failed starts. One fork per layout."""
    rows = []
    expected = read(robot.ROOT/'scores/sources.json')
    for i in range(22):
        stem = robot.ROOT/'paired'/split/f'full-{i:03d}'
        for file in (stem.with_suffix('.json'),stem.with_suffix('.npz')):
            if digest(file)!=expected[file.relative_to(robot.ROOT).as_posix()]:
                raise ValueError('Changed V124 training record')
        path = stem.with_suffix('.json')
        record = read(path)
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
            x = z['state'].astype(float)
            drift = np.linalg.norm(x[:,1:,:2]-x[0,1:,:2],axis=-1).max(1)*1000.
            tilted = inclination(x[:,:,3:7]).max(1)>=45.
            miss = 1000.*np.linalg.norm(x[-1,0,:2]-z['goal'])
            ticks = z['ticks']
        options = []
        for k in range(1,min(3,len(record['actions']))):
            if drift[:ticks[k]+1].max()>20. or tilted[:ticks[k]+1].any():
                continue
            pair = contrast(record['plans'][k])
            if pair is None:
                continue
            score,j = pair
            hazard = drift[ticks[k]:ticks[k+1]+1].max()
            # On a severe tip, branch at the last eligible early command.
            options.append((k if tilted.any() else 0,hazard>20.,score+.35*hazard,k,j))
        if options:
            _,breach,score,k,j = max(options)
            rows.append(((tilted.any(),breach,miss>10. or drift.max()>20.,score,-i),
                         (i,j,digest(path),record['plans'][:k+1])))
    if len(rows)<COUNT:
        raise ValueError('Insufficient eligible forks')
    return [entry for _,entry in sorted(rows,reverse=True)[:COUNT]]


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
            cache.update(follow=None,moves=0,target_steps=[0],spin=cache['specialist'],cautious=False)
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
