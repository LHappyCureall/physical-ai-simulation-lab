"""V140. Spend the third expansion on clutter or an uncertain two-push finish."""
from math import hypot
from guard_lab import planner as parent
from pivot_lab import actor,fast as earlier


def finish(f,goal):
    """A two-push solution must leave 5 mm of drift margin and hit across materials."""
    if len(f['commands'])!=2 or not f['feasible']:
        return False
    x,y = f['path'][-1][0][:2]
    return (f['peak_mm']<=15. and f['predicted_hit_mass']>=.6
            and hypot(x-goal[0],y-goal[1])<=.009)


class Adaptive(actor.Strategy,parent.Strategy):
    def children(self,layer,paths,safe,rank,depth):
        if self.remaining>=3 and depth>=3 and any(finish(f,self.goal) for f in self.pool):
            return None
        return super().children(layer,paths,safe,rank,depth)


def plan(observed, goal, remaining, models, inferred, mode, history):
    """Return the verified shortlist for the final V140 risk review."""
    if not history:
        return parent.plan(observed, goal, remaining, models, inferred, 'full', history)
    cache = models[2]
    cache['disable134'] = False
    kind = earlier.Strategy if mode=='nodepth' else Adaptive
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
