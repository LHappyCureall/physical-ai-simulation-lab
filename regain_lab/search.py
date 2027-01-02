"""V176. Offer brake and directional recoveries to the existing verified search."""
import numpy as np
from guard_lab import planner as parent
from phase_lab import fast
from repeat_lab import budget
from . import side,topup


def augment(state,origin,goal,remaining,mu,geometry,cache,mode,event,moves,trace):
    if mode!='norunout':
        trace['topup'] = topup.propose(state,origin,goal,mu,geometry,event)
    if mode!='noside' and side.active(state,origin,goal,remaining):
        trace['active'] = True
        trace['side'] = side.propose(cache['side174'],state,origin,goal,mu,geometry)
    pool = trace['topup']['commands']+trace['side']
    if not pool:
        return []
    # Same five material lanes even when the parent shortlist used the fast screen.
    preds = cache['sweep'].rollout(state,origin,goal,geometry,mu,np.array(pool),np.zeros(len(pool),int))
    trace['predictions'] = preds.tolist()
    known = set(map(tuple,moves))
    for cmd,z in zip(pool,preds,strict=True):
        if tuple(cmd) not in known and z[2]<.012 and z[0]<np.linalg.norm(goal-state[0,:2])+.012:
            trace['added'].append(cmd)
            known.add(tuple(cmd))
    return trace['added']


def plan(observed,goal,remaining,models,inferred,mode,history,event):
    if not history or mode=='nobudget':
        return fast.plan(observed,goal,remaining,models,inferred,'full',history)
    trace = dict(topup=dict(commands=[]),side=[],added=[],active=False,predictions=[])

    class Strategy(budget.Strategy):
        def initial(self,geometry,cache,cap):
            moves,bodies = super().initial(geometry,cache,cap)
            if len(moves):
                more = augment(self.state,self.origin,self.goal,self.remaining,self.mu,geometry,
                               cache,mode,event,moves,trace)
                if more:
                    return np.vstack((moves,more)),np.r_[bodies,np.zeros(len(more),int)]
            return moves,bodies

    cache = models[2]
    cache['disable134'] = False
    cache['engine'].dispatch = parent.dispatch.launch
    cache['spin'] = cache['specialist']
    result = parent.base.decide(observed,goal,remaining,models,inferred,'full',history,
                                factory=parent.factory_for('full',Strategy))
    if not result['commands'] and result.get('reason')=='no verified trajectory within drift limit':
        # The physical fallback keeps its full search and all five material checks.
        result = parent.retry(result,observed,goal,remaining,models,inferred,'full',history)
    if result['commands']:
        parent.tandem.revise(result,observed,history[0][0],goal,remaining,'noworld',
                             cache,history[-1][3],inferred)
        h = result['horizon']
        selected = h['finalists'][h['selected']]
        h['vector']['selected'] = selected['generated']
        h['reserve']['selected'] = selected['early']
    cache['cautious'] = False
    result['requested_hz'] = 0.
    result["regain"] = trace
    return result
