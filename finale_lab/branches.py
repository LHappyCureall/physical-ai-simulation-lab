"""V118. Execute two verified fourth pushes on separately reset, matched prefixes."""
from copy import deepcopy
from functools import partial
import json

import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from reserve_lab import planner,robot,servo,spin
from rescue_lab.planner import risk,warning

MODES = ('stay','swap')


def alternative(plan):
    h = plan['horizon']
    first = np.asarray(plan['commands'][0][:4])
    options = [(item['cost_m'],i) for i,item in enumerate(h['finalists'])
               if item['feasible'] and np.max(np.abs(first-item['commands'][0][:4]))>=.002]
    return min(options)[1] if options else None


def schedule(split):
    """All historical training resets with two sufficiently different verified strokes."""
    rows = []
    for i in range(22):
        path = robot.ROOT/'paired'/split/f'full-{i:03d}.json'
        record = read(path)
        if len(record['actions'])<4:
            continue
        j = alternative(record['plans'][3])
        if j is not None:
            rows.append((i,j,digest(path),record['plans'][:4]))
    return rows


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
            cache.update(follow=None,moves=0,target_steps=[0],spin=cache['angular'],cautious=False)
        if k==4:
            return planner.plan(state,goal,remaining,models,layout,'full',history)
        source,alt,_,prefix = self.active
        result = deepcopy(prefix[k])
        result['branch'] = dict(source=source,alternative=alt,historical_ms=result.pop('planning_ms'))
        if k:
            h = result['horizon']
            if k==3 and mode=='swap':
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


def run(args):
    from refine_lab.arm import collect
    if tuple(args.modes)!=MODES or args.count or args.renders!=6 or digest(args.model)!=digest(robot.MODEL):
        raise ValueError('Use the frozen controller and complete branch pairs')
    rows = schedule(args.split)
    _,splits,source = robot.protocol('paired')

    def protocol(block):
        def generate(split):
            layouts = source(split)
            return [layouts[r[0]] for r in rows]
        return MODES,splits,generate

    replay = Replay(rows)
    collect(args,'branches',replay,protocol,label='V118',select_servo=servo.select,
            shapes=robot.arm_layout,extra=dict(sources=[r[0] for r in rows],swaps=[r[1] for r in rows],
            source_sha256=[r[2] for r in rows],servo_fast_hz=30,
            feedback='Repeat stored commands with RGB-D feedback. Replan push five from new images.',
            timing='Historical command replay, except final replan. Excluded from latency statistics.'))
    if replay.count!=2*len(rows):
        raise ValueError('Incomplete contrast')
