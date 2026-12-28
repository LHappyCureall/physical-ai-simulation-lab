"""V112. Soft admission, one safe retry, and angular feedback on the chosen command."""
from functools import partial

import numpy as np

from lateral_lab import planner as lateral
from reach_lab import contact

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


def risk(plan):
    w = plan.get('horizon',{}).get('warning',{})
    return w.get('radius_deg',0.)>=20. or w.get('tail_prob',0.)>=.15


def allocate(prediction,bodies,generated,side,depth,adaptive,cautious,fallback):
    """Preserve all selected proposals and add coverage when feasibility looks weak."""
    ids,limit,uncertain = sweep.allocate(prediction,bodies,generated,side,depth,adaptive)
    extra = 8*int(fallback)+6*int(cautious and adaptive)
    if extra:
        order = np.argsort(np.rint(1.e5*prediction[:,0]),kind='stable')
        free = order[~np.isin(order,ids)]
        if fallback:
            free = np.r_[free[~generated[free]],free[generated[free]]]
        ids = np.sort(np.r_[ids,free[:extra]])
    return ids,limit+extra,uncertain


class Strategy(prior.Strategy):
    def initial(self,geometry,cache,cap):
        if self.remaining==4:
            moves,bodies = base.initial(self.state,self.goal,geometry,cache,cap,False)
        else:
            moves,bodies = Directional.initial(self,geometry,cache,cap)
        allow = not cache['moves']
        start = len(moves)
        support = cutoff = None
        if self.remaining==4:
            net = cache['control' if self.mode=='nolearn' else 'generator']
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
        scores = np.round(predictions[:,0]*1000.,2)
        if self.remaining==4:
            support = float(learn.support(net,self.state,self.origin,self.goal,geometry,self.mu,
                                          scores_mm=scores,generated=len(moves)-start))
            cutoff = float(learn.threshold(net))
            if not (0.<=support<=1. and 0.<=cutoff<=1.):
                raise ValueError('Invalid feasibility estimate')
        adaptive = self.mode!='fixed'
        cautious = self.remaining<4 and self.mode!='norisk' and cache.get('cautious',False)
        fallback = support is not None and self.mode!='nolearn' and start>0 and support<cutoff
        indices,limit,self.uncertain = allocate(predictions,bodies,generated,side,cap,adaptive,
                                               cautious,fallback)
        self.has_feasible = False
        self.generated = {(int(bodies[i]),tuple(moves[i])) for i in indices if i>=start}
        proposals = [dict(command=moves[i].tolist(),body=int(bodies[i]),kept=i in indices)
                     for i in range(start,len(moves))]
        self.record = dict(support=support,cutoff=cutoff,fallback=fallback,cautious=cautious,
                           generated=len(proposals),kept=len(self.generated),selected=False,
                           mode=self.mode,device=screen.device,cap=limit,candidates=len(moves),
                           retained=len(indices),hypotheses=5,adaptive=adaptive,proposals=proposals,
                           allow_neighbor=allow,uncertain=self.uncertain,indices=indices.tolist(),
                           scores_mm=scores.tolist())
        return moves[indices],bodies[indices]


    def reviews(self,cap,depth):
        if self.record['cautious'] and self.record['adaptive'] and depth==1:
            return super().reviews(cap,depth)+1
        return super().reviews(cap,depth)


def short_contacts(state,goal,geometry,mu):
    """Short forward travel starts at the modelled rear face. Approach is separate."""
    p = state[0,:2]
    delta = goal-p
    distance = np.linalg.norm(delta)
    # Fifteen approach headings, including oblique pushes beside a blocked lane.
    turn,lever,gain = np.meshgrid([0,-6,6,-12,12,-20,20,-32,32,-46,46,-61,61,-74,74],
                                  [0.,-.009,.009,-.018,.018],[1.,.60,.32],indexing='ij')
    angle = np.arctan2(delta[1],delta[0])+np.deg2rad(turn.ravel())
    reach = np.clip(distance*(1.+.45*(mu-.30)),.010,.030)
    travel = np.clip(reach*gain.ravel(),.004,.030)
    moves,ok = contact.rays(geometry,p,angle,lever.ravel(),travel,margin=.004)
    return moves[ok],travel[ok],turn.ravel()[ok]


def compact(moves,travel,turn,predictions,limit=16):
    """Reserve alternatives over direction and travel before filling by robust cost."""
    if not np.isfinite(predictions).all():
        raise ValueError('Invalid recovery screen')
    loss = predictions[:,0]+.5*predictions[:,1]+1.5*predictions[:,2]
    order = np.argsort(np.rint(1.e5*loss),kind='stable')
    reps = []
    for band in (abs(turn)<=12,turn>12,turn< -12):
        for mask in (travel<=.011,travel>.011):
            reps.extend(order[(band & mask)[order]][:2])
    ids = list(dict.fromkeys([*reps,*order]))[:limit]
    return moves[ids]


class Short(Strategy):
    """A one-action physical retry in the existing time and push accounting."""
    short_only = True

    def initial(self,geometry,cache,cap):
        self.generated = set()
        self.has_feasible = False
        labels = np.zeros(len(self.retry),dtype=int)
        return self.retry,labels

    def reviews(self,cap,depth):
        return 5

    def children(self,*args):
        return None


def retry(original,observed,goal,remaining,models,inferred,mode,history):
    """Only a rejected search can enter here. No extra arm action is granted."""
    h = original['horizon']
    if original['commands'] or any(f['feasible'] for f in h['finalists']):
        raise ValueError('Retry requested with an admissible primary plan')
    first = {k:v for k,v in h.items() if k!='vector'}
    detail = dict(primary=first,proposed=0,retained=0,success=False)
    geometry = contact.frame(observed,inferred)
    mu = original['estimated_friction']
    moves,travel,turn = short_contacts(observed,goal,geometry,mu)
    detail['proposed'] = len(moves)
    if not len(moves):
        h['rescue'] = detail
        return original
    pred = models[2]['sweep'].rollout(observed,history[0][0],goal,geometry,mu,moves,np.zeros(len(moves),int))
    commands = compact(moves,travel,turn,pred)
    detail['retained'] = len(commands)

    def factory(*args):
        strategy = Short(*args)
        strategy.record = h['vector']
        strategy.retry = commands
        return strategy

    result = base.decide(observed,goal,remaining,models,inferred,mode,history,factory=factory)
    detail['success'] = bool(result['commands'])
    result['horizon']['rescue'] = detail
    return result


def warning(result,observed,goal,models,inferred,history,predict):
    """A proof about today's ranking does not bound risk on the next step."""
    h = result['horizon']
    j = h['selected']
    row = h['lateral']['rows'][j]
    if row['radius_deg'] is not None:
        radius,tail,source = row['radius_deg'],row['tail_prob'],'ranked'
    else:
        winner = h['finalists'][j]
        estimate = lateral.rotation(models[2],[winner],observed,goal,result['estimated_friction'],
                                    result['estimated_mass'],history[-1][3],inferred,
                                    forecast=predict,allow_single=True)
        _,radius,tail = estimate[0]
        source = 'shortcut' if h['tandem']['world_skipped'] else 'single'
    if not (np.isfinite(radius) and radius>=0. and 0.<=tail<=1.):
        raise ValueError('Bad angular uncertainty')
    return dict(radius_deg=radius,tail_prob=tail,source=source)


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in robot.BLOCKS['ablate'][2]:
        raise ValueError('Unknown V112 policy')
    result = base.decide(observed,goal,remaining,models,inferred,mode,history,factory=Strategy)
    if (history and mode!='norecovery' and not result['commands']
            and result.get('reason')=='no verified trajectory within drift limit'):
        result = retry(result,observed,goal,remaining,models,inferred,mode,history)
    if history and result['commands']:
        predict = partial(spin.forecast,history=history)
        tandem.revise(result,observed,history[0][0],goal,remaining,
                      'noworld' if mode=='norisk' else 'full',models[2],history[-1][3],
                      inferred,forecast=predict)
        h = result['horizon']
        h['vector']['selected'] = h['finalists'][h['selected']]['generated']
        if mode!='norisk':
            h['warning'] = warning(result,observed,goal,models,inferred,history,predict)
    models[2]['cautious'] = risk(result)
    policy = servo.select('full',len(history),result)
    result['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return result
