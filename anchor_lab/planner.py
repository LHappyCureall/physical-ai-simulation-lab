"""V108. Feasibility-gated proposal admission with feedback from angular risk."""
import numpy as np

from lateral_lab.actions import Strategy as Directional
from passage_lab import planner as base,servo
from tandem_lab import planner as tandem
from vector_lab import planner as prior,sweep
from . import learn,robot,spin

warmup = prior.warmup


def load_models(path=robot.MODEL):
    models = tandem.load_models(robot.SECOND)
    models[2].update(spin=spin.load(robot.WORLD),generator=learn.load(path),
                     control=learn.load(robot.CONTROL),sweep=sweep.Sweep())
    return models


def should_restore(mode,support,cutoff,conventional):
    """A missing conventional pool cannot replace an admissible learned stroke."""
    if support is None:
        return False
    if not (0.<=support<=1. and 0.<=cutoff<=1.):
        raise ValueError('Invalid support estimate')
    return mode!='nofallback' and conventional>0 and support<cutoff


def risk(plan):
    """Only confidence from the preceding chosen stroke can affect the next search."""
    h = plan.get('horizon',{})
    if not h.get('lateral') or h.get('selected') is None:
        return False
    r = h['lateral']['rows'][h['selected']]
    return bool((r['radius_deg'] or 0.)>=20. or (r['tail_prob'] or 0.)>=.15)


def allocate(prediction,bodies,generated,side,depth,adaptive,cautious,fallback,start):
    """Keep the complete conventional pool on fallback. Otherwise spend risk reserve."""
    ids,limit,uncertain = sweep.allocate(prediction,bodies,generated,side,depth,adaptive)
    if fallback:
        return np.arange(start),start,uncertain
    if cautious and adaptive:
        limit += 6
        ranked = np.argsort(np.rint(1.e5*prediction[:,0]),kind='stable')
        missing = ranked[~np.isin(ranked,ids)]
        ids = np.sort(np.r_[ids,missing[:6]])
    return ids,limit,uncertain


class Strategy(prior.Strategy):
    force_on = False

    def initial(self,geometry,cache,cap):
        if self.remaining==4:
            moves,bodies = base.initial(self.state,self.goal,geometry,cache,cap,False)
        else:
            moves,bodies = Directional.initial(self,geometry,cache,cap)
        allow = not cache['moves']
        start = len(moves)
        support = cutoff = None
        if self.remaining==4:
            net = cache['control' if self.mode=='norl' else 'generator']
            support = float(learn.support(net,self.state,self.origin,self.goal,geometry,self.mu))
            cutoff = float(learn.threshold(net))
            u,b = learn.propose(net,self.state,self.origin,self.goal,geometry,self.mu,
                               allow_neighbor=allow,limit=16)
            moves,bodies = np.vstack((moves,u)),np.r_[bodies,b]
        if not len(moves):
            return moves,bodies
        screen = cache['sweep']
        predictions = screen.rollout(self.state,self.origin,self.goal,geometry,self.mu,moves,bodies)
        if not np.isfinite(predictions).all():
            raise ValueError('Invalid dynamics screen')
        side = np.array([tuple(u) in self.added for u in moves])
        generated = np.arange(len(moves))>=start
        adaptive = self.mode!='fixed'
        cautious = self.remaining<4 and self.mode!='noworld' and cache.get('cautious',False)
        fallback = should_restore(self.mode,support,cutoff,start)
        if self.remaining==4 and self.force_on:
            fallback = start>0
        indices,limit,self.uncertain = allocate(predictions,bodies,generated,side,cap,adaptive,
                                               cautious,fallback,start)
        self.has_feasible = False
        self.generated = {(int(bodies[i]),tuple(moves[i])) for i in indices if i>=start}
        proposals = [dict(command=moves[i].tolist(),body=int(bodies[i]),kept=i in indices)
                     for i in range(start,len(moves))]
        self.record = dict(support=support,cutoff=cutoff,fallback=fallback,cautious=cautious,
                           generated=len(proposals),kept=len(self.generated),selected=False,
                           mode=self.mode,device=screen.device,cap=limit,candidates=len(moves),
                           retained=len(indices),hypotheses=5,adaptive=adaptive,proposals=proposals,
                           allow_neighbor=allow,uncertain=self.uncertain,indices=indices.tolist(),
                           scores_mm=np.round(predictions[:,0]*1000.,2).tolist())
        return moves[indices],bodies[indices]


    def reviews(self,cap,depth):
        if self.record['cautious'] and self.record['adaptive'] and depth==1:
            return super().reviews(cap,depth)+1
        return super().reviews(cap,depth)


class ForceRestore(Strategy):
    """Offline intervention only, for observing both arms of a fallback decision."""
    force_on = True


def plan(observed,goal,remaining,models,inferred,mode,history,*,force_on=False):
    if force_on and (remaining!=4 or mode!='full'):
        raise ValueError('Only the post-probe intervention may force admission')
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in robot.BLOCKS['ablate'][2]:
        raise ValueError('Unknown V108 policy')
    result = base.decide(observed,goal,remaining,models,inferred,mode,history,
                         factory=ForceRestore if force_on else Strategy)
    if history and result['commands']:
        tandem.revise(result,observed,history[0][0],goal,remaining,
                      'noworld' if mode=='noworld' else 'full',models[2],history[-1][3],
                      inferred,forecast=spin.forecast)
        h = result['horizon']
        h['vector']['selected'] = h['finalists'][h['selected']]['generated']
    models[2]['cautious'] = risk(result)
    policy = servo.select('full',len(history),result)
    result['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return result
