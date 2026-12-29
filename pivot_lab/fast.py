"""Limit expensive lookahead only after a robust two-stroke queue exists."""
from focus_lab.fast import Strategy as Earlier
from guard_lab import planner as parent
from . import actor


class Strategy(actor.Strategy, Earlier):
    def children(self,layer,paths,safe,rank,depth):
        if self.remaining>=3 and depth>=3 and any(
                len(f['commands'])==2 and f['feasible'] and f['peak_mm']<=18.
                for f in self.pool):
            return None
        return super().children(layer,paths,safe,rank,depth)


class Unlimited(actor.Strategy, Earlier):
    """V132 expansion policy with the same generated commands."""


def plan(observed, goal, remaining, models, inferred, mode, history):
    """Return the verified shortlist for the final V136 risk review."""
    if not history:
        return parent.plan(observed, goal, remaining, models, inferred, 'full', history)
    cache = models[2]
    cache['disable134'] = mode=='noactor'
    kind = Unlimited if mode=='nobudget' else Strategy
    cache['engine'].dispatch = parent.dispatch.launch
    cache['spin'] = cache['specialist']
    result = parent.base.decide(observed, goal, remaining, models, inferred, 'full', history,
                                factory=parent.factory_for('full', kind))
    if (not result['commands'] and
            result.get('reason') == 'no verified trajectory within drift limit'):
        result = parent.retry(result, observed, goal, remaining, models, inferred, 'full', history)
    if result['commands']:
        parent.tandem.revise(result, observed, history[0][0], goal, remaining, 'noworld',
                             cache, history[-1][3], inferred)
        h = result['horizon']
        selected = h['finalists'][h['selected']]
        h['vector']['selected'] = selected['generated']
        h['reserve']['selected'] = selected['early']
    # The final angular warning and requested cadence are assigned by commit().
    cache['cautious'] = False
    result['requested_hz'] = 0.
    return result
