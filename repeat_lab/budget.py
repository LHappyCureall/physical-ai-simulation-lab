"""V148. Deterministic GPU screen width and contact tree depth."""
from math import hypot

import numpy as np

from guard_lab import planner as parent
from phase_lab import fast
from vector_lab.sweep import Sweep


class Narrow(Sweep):
    """Keep both extreme responses and nominal yaw in column 2 of Sweep.rollout."""
    def __init__(self,device):
        super().__init__(device)
        self.gain = self.tensor([.78,1.12,1.])


def lanes(state,origin,goal,remaining,mu,cautious):
    """The second-stroke feasibility model always receives its five-lane features."""
    if remaining==4 or mu>.40:
        return 5
    drift = np.linalg.norm(state[1:,:2]-origin[1:,:2],axis=1).max()
    delta = goal-state[0,:2]
    offsets = state[1:,:2]-state[0,:2]
    alpha = np.clip((offsets@delta)/max(float(delta@delta),1.e-10),0.,1.)
    clearance = np.linalg.norm(offsets-alpha[:,None]*delta,axis=1).min()
    # The batched surrogate starts overlap at 52 mm. Ask for 3 mm margin,
    # doubled when the previous angular estimate flagged a difficult stroke.
    return 3 if drift<.014 and clearance>(.058 if cautious else .055) else 5


def expand(pool,goal):
    """Deepen a promising handoff, or keep searching if no first action is safe."""
    if not any(q['feasible'] for q in pool):
        return True
    for q in pool:
        if len(q['commands'])==2 and q['feasible'] and q['peak_mm']<=17.5:
            x,y = q['path'][-1][0][:2]
            if hypot(x-goal[0],y-goal[1])<.035:
                return True
    return False


class Strategy(fast.Adaptive):
    def initial(self,geometry,cache,cap):
        n = lanes(self.state,self.origin,self.goal,self.remaining,self.mu,cache.get('cautious',False))
        # A shallow copy prevents this decision from changing the next policy's screen.
        local = dict(cache,sweep=cache['narrow148']) if n==3 else cache
        moves,bodies = super().initial(geometry,local,cap)
        if len(moves):
            self.record['hypotheses'] = n
            self.meter = dict(lanes=n,device=self.record['device'],width=self.record['candidates'],
                              screen_cells=n*self.record['candidates'],truncated=False)
        return moves,bodies

    def children(self,layer,paths,safe,rank,depth):
        if depth==3 and not expand(self.pool,self.goal):
            self.meter['truncated'] = True
            return None
        return super().children(layer,paths,safe,rank,depth)

    def settings(self):
        return dict(**super().settings(),budget148=self.meter)


def plan(observed,goal,remaining,models,inferred,mode,history):
    if not history or mode=='nobudget':
        return fast.plan(observed,goal,remaining,models,inferred,'full',history)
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
    return result
