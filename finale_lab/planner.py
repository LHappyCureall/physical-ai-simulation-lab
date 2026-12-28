"""V120. Compare immediate placement with a verified two-contact finish."""
from functools import partial
import os
from time import perf_counter

from fidelity_lab.native import Verifier
from reach_lab.robot import V33_WEIGHTS

import numpy as np

from passage_lab import planner as base
from reach_lab import contact
from rescue_lab.planner import short_contacts,compact,warning,risk
from reserve_lab import planner as previous
from reserve_lab.planner import bridges
from tandem_lab import planner as tandem
from . import dispatch,robot,servo,spin,tip,value

WORKERS = min(12,os.cpu_count() or 1)


def warmup(models,layout,gpu=False):
    # Both physical arms use the same worker count. Replay may explicitly supply a single worker.
    start = perf_counter()
    engine = Verifier(V33_WEIGHTS,workers=WORKERS)
    engine.workers = WORKERS
    models[2]['engine'] = engine
    loaded = perf_counter()
    models[2]['sweep'].warmup()
    return dict(verifier_ms=1000*(loaded-start),sweep_ms=1000*(perf_counter()-loaded))
select_servo = servo.select


def load_models(path=robot.MODEL):
    dispatch.load()
    models = previous.load_models(path)
    models[2].update(transfer=spin.load(robot.WORLD),terminal120=value.load(robot.VALUE),
                     inclination=tip.load())
    return models


def terminal_cost(pred):
    return np.clip(-.006*value.utility(pred),-.006,.006)


def pairs(end,goal,geometry,mu):
    """Prefer a goal-centered contact, with an oblique alternative on each side."""
    p = end[0,:2]
    d = goal-p
    theta = np.arctan2(d[1],d[0])
    turn = np.deg2rad([0.,0.,0.,-8.,8.,-18.,18.,-35.,35.])
    arm = np.array([0.,.007,-.007,.005,-.005,-.013,.013,.009,-.009])
    travel = np.linalg.norm(d)*np.cos(turn)*np.clip(1.+.45*(mu-.30),.95,1.12)
    u,ok = contact.rays(geometry,p,theta+turn,arm,travel+.001)
    return u[ok]


def price(pool,net,tilt_net,state,origin,goal,mu,settings):
    if not pool:
        return
    u = np.array([r['commands'][0] for r in pool])
    x = np.array([r['path'][0] for r in pool])
    danger,odds = tip.predict(tilt_net,state,u,x,mu)
    pred = None
    fees = np.zeros(len(u))
    if settings['value']:
        pred = value.predict(net,state,origin,goal,settings['remaining'],mu,u,x)
        fees = terminal_cost(pred)
    for j,item in enumerate(pool):
        # 3D support is a ranking penalty. It cannot turn drift infeasibility into admission.
        fee = float(.008*danger[j]) if settings['guard'] else 0.
        item['finish120'] = dict(tip=float(danger[j]),tip_m=fee,tilt_prob=odds[j].tolist(),
            return_m=float(fees[j]),success=None if pred is None else float(pred['success'][j]),
            return_value=None if pred is None else float(pred['return'][j]),
            miss_mm=None if pred is None else float(pred['miss_mm'][j]))
        item['cost_m'] += fee+float(fees[j])


class Strategy(previous.Strategy):
    @property
    def joint(self):
        return self.remaining==2 and self.mode!='noreturn' and not getattr(self,'short_only',False)

    def initialize(self,cache):
        super().initialize(cache)
        self.qnet = cache['terminal120']
        self.lean = cache['inclination']
        self.pool = []
        self.meta = dict(joint=self.joint,value=self.mode!='noreturn' and self.remaining<=2,
                         guard=self.mode!='notip',remaining=self.remaining,
                         parent_count=0,child_count=0)

    def log(self,item,*args):
        super().log(item,*args)
        self.pool.append(item)

    def settings(self):
        price(self.pool,self.qnet,self.lean,self.state,self.origin,self.goal,self.mu,self.meta)
        return dict(**super().settings(),terminal120=self.meta)

    def reviews(self,cap,depth):
        if self.joint:
            return 3 if depth==1 else 2
        return super().reviews(cap,depth)

    def children(self,layer,p,safe,rank,depth):
        if not self.joint:
            return super().children(layer,p,safe,rank,depth)
        end = p[:,0,0]
        # Rank the nominal parents *before* spending the five-lane verification budget.
        pred = value.predict(self.qnet,self.state,self.origin,self.goal,2,self.mu,layer.commands[:,0],end)
        left = np.linalg.norm(end[:,0,:2]-self.goal,axis=1)
        spare = .020-np.linalg.norm(end[:,1:,:2]-self.origin[1:,:2],axis=-1).max(1)
        use = np.flatnonzero(safe & (left>.006))
        if not len(use):
            return None
        merit = .38*rank+terminal_cost(pred)+.65*np.maximum(.006-spare,0.)
        chosen = use[base.reach._diverse(layer.commands[use],merit[use],5,.12)]
        proposed,parents = [],[]
        for i in chosen:
            g = contact.frame(end[i],self.layout)
            extra = pairs(end[i],self.goal,g,self.mu)
            regular = base.actions.finish(end[i],self.goal,g,compact=True)
            options = np.vstack((extra[:2],regular[::3][:2],extra[2:4],regular))[:4]
            proposed.extend(options)
            parents.extend([int(i)]*len(options))
        self.meta.update(parent_count=len(set(parents)),child_count=len(parents))
        return (np.array(proposed),parents) if parents else None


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
    cache['engine'].dispatch = dispatch.launch if mode in robot.BLOCKS['ablate'][2] else None
    if mode=='v116':
        return previous.plan(observed,goal,remaining,models,inferred,'full',history)
    cache['spin'] = cache['angular'] if mode=='nospin' else cache['transfer']
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in robot.BLOCKS['ablate'][2]:
        raise ValueError('Unknown V120 policy')
    result = base.decide(observed,goal,remaining,models,inferred,mode,history,factory=Strategy)
    if (history and not result['commands']
            and result.get('reason')=='no verified trajectory within drift limit'):
        result = retry(result,observed,goal,remaining,models,inferred,mode,history)
    if history and result['commands']:
        predict = partial((previous.spin if mode=='nospin' else spin).forecast,history=history)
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
