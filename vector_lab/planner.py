"""V104. Generate new executable contacts, then replan from measured RGB-D."""
from time import perf_counter

import numpy as np

from lateral_lab.actions import Strategy as Directional
from passage_lab import planner as base,servo
from tandem_lab import planner as tandem
from . import learn,robot,spin,sweep


def load_models(path=robot.MODEL):
    models = tandem.load_models(robot.SECOND)
    models[2].update(spin=spin.load(robot.WORLD),generator=learn.load(path),
                     control=learn.load(robot.CONTROL),sweep=sweep.Sweep())
    return models


def warmup(models,layout,gpu=False):
    setup = base.warmup(models,layout,gpu=gpu)
    t = perf_counter()
    models[2]['sweep'].warmup()
    setup['sweep_ms'] = (perf_counter()-t)*1000.
    return setup


class Strategy(Directional):
    def initial(self,geometry,cache,cap):
        if self.remaining==4:
            moves,bodies = base.initial(self.state,self.goal,geometry,cache,cap,False)
        else:
            moves,bodies = super().initial(geometry,cache,cap)
        allow = not cache['moves']
        start = len(moves)
        if self.remaining==4 and self.mode!='nogen':
            net = cache['control' if self.mode=='norl' else 'generator']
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
        indices,limit,self.uncertain = sweep.allocate(predictions,bodies,generated,side,cap,adaptive)
        self.has_feasible = False
        self.generated = {(int(bodies[i]),tuple(moves[i])) for i in indices if i>=start}
        proposals = [dict(command=moves[i].tolist(),body=int(bodies[i]),kept=i in indices)
                     for i in range(start,len(moves))]
        self.record = dict(generated=len(proposals),kept=len(self.generated),selected=False,
                           mode=self.mode,device=screen.device,cap=limit,candidates=len(moves),
                           retained=len(indices),hypotheses=5,adaptive=adaptive,proposals=proposals,
                           allow_neighbor=allow,uncertain=self.uncertain,indices=indices.tolist(),
                           scores_mm=np.round(predictions[:,0]*1000.,2).tolist())
        return moves[indices],bodies[indices]

    def reviews(self,cap,depth):
        if cap==1:
            return 5
        return (2,2,1,1)[depth-1]

    def children(self,layer,p,safe,rank,depth):
        # Reserve a fourth level for a search still lacking a safe queue.
        if depth==4 and self.record['adaptive'] and self.has_feasible:
            return None
        count = {2:4,3:2,4:2}[depth]
        result = base.extend(layer,p,safe,rank,self.state,self.goal,self.origin,self.layout,
                             depth,'full',parent_limit=count)
        if result is None:
            return None
        moves,parents = result
        # Spread the second level across a smaller set of samples per parent.
        limit = {2:4,3:3,4:3}[depth]
        indices = []
        for i in dict.fromkeys(parents):
            group = np.flatnonzero(np.asarray(parents)==i)
            indices.extend(group[np.linspace(0,len(group)-1,min(len(group),limit)).round().astype(int)])
        return moves[indices],[parents[i] for i in indices]

    def log(self,item,*args):
        super().log(item,*args)
        self.has_feasible |= item['feasible']
        item['generated'] = (item['body'],tuple(item['commands'][0])) in self.generated

    def settings(self):
        return dict(**super().settings(),vector=self.record)


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in robot.BLOCKS['ablate'][2]:
        raise ValueError('Unknown V104 policy')
    result = base.decide(observed,goal,remaining,models,inferred,mode,history,factory=Strategy)
    if history and result['commands']:
        tandem.revise(result,observed,history[0][0],goal,remaining,
                      'noworld' if mode=='noworld' else 'full',models[2],history[-1][3],
                      inferred,forecast=spin.forecast)
        h = result['horizon']
        h['vector']['selected'] = h['finalists'][h['selected']]['generated']
    policy = servo.select('full',len(history),result)
    result['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return result
