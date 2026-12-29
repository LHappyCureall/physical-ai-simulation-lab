"""V130. Spend the angular budget once after material verification.

The caller must run the final descent/rotation review and commit. Until then the
horizon contains the inherited translational ranking without an angular fee.
"""
from guard_lab import planner as parent


class Strategy(parent.Strategy):
    """Stop expanding after a verified two-stroke near-finish."""

    def children(self, layer, paths, safe, rank, depth):
        if depth == 3 and self.remaining >= 3 and any(
                len(f['commands']) == 2 and f['feasible'] and
                f['peak_mm'] <= 16. and f['predicted_hit_mass'] >= .5 for f in self.pool):
            return None
        return super().children(layer, paths, safe, rank, depth)


def plan(observed, goal, remaining, models, inferred, mode, history):
    """Return the verified shortlist for the final V132 risk review."""
    if mode == 'nofast' or not history:
        return parent.plan(observed, goal, remaining, models, inferred, 'full', history)
    cache = models[2]
    cache['engine'].dispatch = parent.dispatch.launch
    cache['spin'] = cache['specialist']
    result = parent.base.decide(observed, goal, remaining, models, inferred, 'full', history,
                                factory=parent.factory_for('full', Strategy))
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
