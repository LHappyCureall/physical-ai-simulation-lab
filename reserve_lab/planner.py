"""V116. Expand contacts early when the remaining push budget looks inadequate."""
from functools import partial

import numpy as np

from lateral_lab.actions import Strategy as Directional
from passage_lab import planner as base
from reach_lab import contact
from rescue_lab import planner as previous
from rescue_lab.planner import short_contacts,compact,warning,risk
from tandem_lab import planner as tandem
from . import lift,reach,robot,servo,spin

warmup = previous.warmup
select_servo = servo.select


def load_models(path=robot.MODEL):
    models = previous.load_models(path)
    cache = models[2]
    cache.update(old_spin=cache['spin'],angular=spin.load(robot.WORLD),
                 carry_model=lift.load(),quota=reach.load())
    return models


def trigger(pred):
    return pred['urgency']>=.40 or pred['shortfall_mm']>=6.


def bridges(state,goal,geometry,mu,remaining,estimate):
    """Move toward the goal or a lateral waypoint while a correction remains."""
    if remaining not in (2,3):
        raise ValueError('A bridge requires a following action')
    point = state[0,:2]
    delta = goal-point
    distance = np.linalg.norm(delta)
    quota = max(.004,(distance-.008)/remaining)
    gain = np.clip(1.+.45*(mu-.30),.94,1.12)
    pace = np.clip(.001*estimate['progress_mm'],quota,.85*distance)
    lengths = np.array([1.3*quota, max(.72*distance,pace), distance+.002])*gain
    angle,lever,travel = np.meshgrid([0,9,-9,18,-18,32,-32,48,-48],[0.,.008,-.008],
                                      lengths,indexing='ij')
    heading = np.arctan2(delta[1],delta[0])+np.deg2rad(angle.ravel())
    # Longer than the remaining quota, with clearance for off-axis contact.
    commands,allowed = contact.rays(geometry,point,heading,lever.ravel(),
                                    travel.ravel(),margin=.004)
    return commands[allowed]


class Strategy(previous.Strategy):
    def initialize(self,cache):
        self.net = cache['quota']
        self.carry = cache['carry_model']
        self.early = set()
        self.data = dict(reach=None,active=False,offered=0,kept=0,selected=False,
                         protected=self.mode!='nolift',candidates=[])

    def initial(self,geometry,cache,cap):
        self.initialize(cache)
        if self.remaining in (2,3) and self.mode!='noearly':
            estimate = reach.predict(self.net,self.state,self.origin,self.goal,self.remaining,self.mu)
            self.data.update(reach=estimate,active=trigger(estimate))
        if not self.data['active']:
            return super().initial(geometry,cache,cap)
        # Keep the same shortlist size. Supplement the original pool before the GPU pass.
        moves,bodies = Directional.initial(self,geometry,cache,cap)
        known = set(map(tuple,moves))
        additional = bridges(self.state,self.goal,geometry,self.mu,self.remaining,estimate)
        extra = list(dict.fromkeys(tuple(a) for a in additional if tuple(a) not in known))
        offset = len(moves)
        if extra:
            moves = np.vstack((moves,extra))
            bodies = np.r_[bodies,np.zeros(len(extra),int)]
        if not len(moves):
            return moves,bodies
        screen = cache['sweep']
        pred = screen.rollout(self.state,self.origin,self.goal,geometry,self.mu,moves,bodies)
        if not np.isfinite(pred).all():
            raise ValueError('Invalid recovery screen')
        side = np.array([tuple(u) in self.added for u in moves])
        early = np.arange(len(moves))>=offset
        cautious = self.mode!='norisk' and cache.get('cautious',False)
        adaptive = self.mode!='fixed'
        ids,limit,self.uncertain = previous.allocate(pred,bodies,early,side,cap,adaptive,cautious,False)
        self.early = {tuple(moves[i]) for i in ids if early[i]}
        self.data.update(offered=len(extra),kept=len(self.early),candidates=[list(x) for x in extra])
        self.has_feasible = False
        self.generated = set()
        self.record = dict(support=None,cutoff=None,fallback=False,cautious=cautious,
                          generated=0,kept=0,selected=False,mode=self.mode,device=screen.device,
                          cap=limit,candidates=len(moves),retained=len(ids),hypotheses=5,
                          adaptive=adaptive,proposals=[],allow_neighbor=not cache['moves'],
                          uncertain=self.uncertain,indices=ids.tolist(),
                          scores_mm=np.round(pred[:,0]*1000.,2).tolist())
        return moves[ids],bodies[ids]

    def advice(self,u,after,value,cache):
        adjusted,probability,fee = super().advice(u,after,value,cache)
        if self.data['reach'] is not None:
            cost,_ = reach.score(self.net,self.state,self.origin,self.goal,self.remaining,self.mu,after)
            adjusted,fee = adjusted+cost,fee+cost
        return adjusted,probability,fee

    def assess(self,paths,peaks,origin,goal,advantage,recovery):
        if self.data['protected']:
            peaks = lift.protect(self.carry,self.state,paths,peaks,origin)
        return base.assess(paths,peaks,origin,goal,advantage,recovery)

    def log(self,item,*args):
        super().log(item,*args)
        item['early'] = not item['body'] and tuple(item['commands'][0]) in self.early

    def settings(self):
        return dict(**super().settings(),reserve=self.data)


class Short(Strategy):
    """A one-action physical retry in the existing time and push accounting."""
    short_only = True

    def initial(self,geometry,cache,cap):
        self.initialize(cache)
        self.data = self.context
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
        strategy.context = h['reserve']
        strategy.retry = commands
        return strategy

    result = base.decide(observed,goal,remaining,models,inferred,mode,history,factory=factory)
    detail['success'] = bool(result['commands'])
    result['horizon']['rescue'] = detail
    return result


def plan(observed,goal,remaining,models,inferred,mode,history):
    cache = models[2]
    cache['spin'] = cache['old_spin'] if mode=='v112' else cache['angular']
    if mode=='v112':
        return previous.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in robot.BLOCKS['ablate'][2]:
        raise ValueError('Unknown V116 policy')
    result = base.decide(observed,goal,remaining,models,inferred,mode,history,factory=Strategy)
    if (history and not result['commands']
            and result.get('reason')=='no verified trajectory within drift limit'):
        result = retry(result,observed,goal,remaining,models,inferred,mode,history)
    if history and result['commands']:
        predict = partial(spin.forecast,history=history)
        tandem.revise(result,observed,history[0][0],goal,remaining,
                      'noworld' if mode=='norisk' else 'full',models[2],history[-1][3],
                      inferred,forecast=predict)
        h = result['horizon']
        h['vector']['selected'] = h['finalists'][h['selected']]['generated']
        h['reserve']['selected'] = h['finalists'][h['selected']]['early']
        if mode!='norisk':
            h['warning'] = warning(result,observed,goal,models,inferred,history,predict)
    models[2]['cautious'] = risk(result)
    policy = servo.select(mode,len(history),result)
    result['requested_hz'] = servo.frequency(policy)
    return result
