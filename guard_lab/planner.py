"""V124. Price early contacts before committing to a physically verified branch."""
from functools import partial

import numpy as np

from reach_lab import contact
from finale_lab import planner as original
from finale_lab.planner import WORKERS, warmup, dispatch, base, tandem, risk, warning
from finale_lab import spin as previous
from . import early,robot,servo,spin

select_servo = servo.select


def load_models(path=robot.MODEL):
    models = original.load_models(path)
    models[2].update(specialist=spin.load(robot.WORLD),intervention=early.load(robot.EARLY))
    return models


class Intervention:
    """Keep the inherited early recovery and all five material checks in every arm."""
    def initialize(self,cache):
        super().initialize(cache)
        self.guard = cache['intervention']

    def settings(self):
        result = super().settings()
        early.price(self.pool,self.guard,self.state,self.origin,self.goal,self.remaining,
                    self.mu,self.guard_mode)
        return result


class Strategy(Intervention,original.Strategy):
    pass


class Short(Intervention,original.Short):
    pass


def factory_for(mode,kind):
    def factory(*args):
        strategy = kind(*args)
        strategy.guard_mode = mode
        return strategy
    return factory


def retry(original_plan,observed,goal,remaining,models,inferred,mode,history):
    """After rejecting every primary trajectory, try only the inherited short strokes."""
    # V116 also uses the string noearly. Keep its older reachability mechanism active.
    internal = 'full' if mode=='noearly' else mode
    h = original_plan['horizon']
    if original_plan['commands'] or any(f['feasible'] for f in h['finalists']):
        raise ValueError('Retry requested with an admissible primary plan')
    first = {k:v for k,v in h.items() if k!='vector'}
    detail = dict(primary=first,proposed=0,retained=0,success=False)
    geometry = contact.frame(observed,inferred)
    mu = original_plan['estimated_friction']
    moves,travel,turn = original.short_contacts(observed,goal,geometry,mu)
    detail['proposed'] = len(moves)
    if not len(moves):
        h['rescue'] = detail
        return original_plan
    pred = models[2]['sweep'].rollout(observed,history[0][0],goal,geometry,mu,moves,np.zeros(len(moves),int))
    commands = original.compact(moves,travel,turn,pred)
    detail['retained'] = len(commands)

    def factory(*args):
        strategy = factory_for(mode,Short)(*args)
        strategy.record = h['vector']
        strategy.context = h['reserve']
        strategy.retry = commands
        return strategy

    result = base.decide(observed,goal,remaining,models,inferred,internal,history,factory=factory)
    detail['success'] = bool(result['commands'])
    result['horizon']['rescue'] = detail
    return result


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode in ('v120','v46'):
        return original.plan(observed,goal,remaining,models,inferred,
                             'full' if mode=='v120' else mode,history)
    if mode not in robot.BLOCKS['ablate'][2]:
        raise ValueError('Unknown V124 policy')
    cache = models[2]
    cache['engine'].dispatch = dispatch.launch
    cache['spin'] = cache['transfer'] if mode=='nospin' else cache['specialist']
    internal = 'full' if mode=='noearly' else mode
    result = base.decide(observed,goal,remaining,models,inferred,internal,history,
                         factory=factory_for(mode,Strategy))
    if (history and not result['commands']
            and result.get('reason')=='no verified trajectory within drift limit'):
        result = retry(result,observed,goal,remaining,models,inferred,mode,history)
    if history and result['commands']:
        predict = partial((previous if mode=='nospin' else spin).forecast,history=history)
        tandem.revise(result,observed,history[0][0],goal,remaining,
                      'full',models[2],history[-1][3],
                      inferred,forecast=predict)
        h = result['horizon']
        h['vector']['selected'] = h['finalists'][h['selected']]['generated']
        h['reserve']['selected'] = h['finalists'][h['selected']]['early']
        h['warning'] = warning(result,observed,goal,models,inferred,history,predict)
    models[2]['cautious'] = risk(result)
    policy = servo.select(mode,len(history),result)
    result['requested_hz'] = servo.frequency(policy)
    return result
