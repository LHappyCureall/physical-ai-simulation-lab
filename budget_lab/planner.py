"""V59–60 reinforcement from executed returns inside a five-lane MPC."""
import numpy as np

from passage_lab import planner as base, servo
from reach_lab import planner as reach
from terminal_lab import planner as old
from . import learn,robot
from .search import Strategy

warmup = base.warmup


def load_models(path=robot.MODEL):
    models = old.load_models(robot.TERMINAL)
    models[2].update(adapted=learn.load(path),initial_budget=learn.load(robot.SEED))
    return models


def adjustment(pool,scores,state,goal,remaining,mode):
    """Costs in metres. Late obstacle moves need evidence of a useful successor."""
    ref = np.array([q['feasible'] for q in pool])
    mean = scores[ref].mean(0) if ref.any() else np.zeros(2)
    axis = goal-state[0,:2]
    distance = np.linalg.norm(axis)
    axis /= max(distance,1.e-8)
    for row,(value,logit) in zip(pool,scores):
        final = np.asarray(row['path'][-1][0][:2])
        first = np.asarray(row['path'][0][0][:2])
        next_miss = np.linalg.norm(first-goal)
        miss = np.linalg.norm(final-goal)
        late = remaining<=2
        budget = -(.014 if late else .006)*np.clip(value-mean[0],-.7,.7)
        policy = -(.00115 if late else .00065)*np.clip(logit-mean[1],-3.,3.)
        if remaining==2 and row['body']:
            credible = len(row['path'])==2 and row['predicted_hit_mass']>=.50 and miss<=.010
            # An obstacle move consumes half of the remaining time. Price it
            # explicitly, with a discount for a verified winning continuation.
            budget += .003 if credible else .015
        if mode=='nobudget':
            budget = 0.
        if mode=='nopolicy':
            policy = 0.
        short = max(0.,float((goal-final)@axis)-.006)
        under = 0.
        if remaining==1:
            under = .44*short+.14*max(0.,miss-.008)+.13*row['sigma_mm']*.001
        elif remaining==2:
            under = .15*max(0.,next_miss-.021)+.10*short
        # Keep a smaller onset term. The original risk term is target-only
        # and therefore systematically favors obstacle moves at high drift.
        onset = row['onset_cost_m']
        pose = row['cost_m']-row['base_cost_m']-onset
        total = row['base_cost_m']+.70*pose+.45*onset+budget+policy+under
        row.update(value=float(value),logit=float(logit),budget_cost_m=float(budget),
                   policy_cost_delta_m=float(policy),underpush_cost_m=float(under),
                   onset_cost_m=.45*onset,pose_cost_m=float(.70*pose),cost_m=float(total))


def choose(pool,mode,seed):
    """Mix a greedy policy with a safe, bounded softmax during acquisition only."""
    prob = np.zeros(len(pool))
    ids = np.array([i for i,r in enumerate(pool) if r['feasible']],dtype=int)
    if not len(ids):
        return None,prob
    cost = np.array([r['cost_m'] for r in pool])
    greedy = ids[cost[ids].argmin()]
    prob[greedy] = 1.
    if mode!='explore':
        return int(greedy),prob
    allowed = ids[cost[ids]<=cost[greedy]+.018]
    weights = np.exp(-(cost[allowed]-cost[greedy])/.010)
    # Equalize the representation of shared first commands.
    _,inv,counts = np.unique(np.array([pool[i]['commands'][0] for i in allowed]),
                           axis=0,return_inverse=True,return_counts=True)
    weights /= counts[inv.ravel()]
    prob *= .35
    prob[allowed] += .65*weights/weights.sum()
    return int(np.random.default_rng(seed).choice(len(pool),p=prob)),prob


def commit(plan,cache,pick,observed,goal,history):
    h = plan['horizon']
    pool,oldpick = h['finalists'],h['selected']
    before = h['learning']['before']
    row = pool[pick]
    if bool(row['body'])!=bool(pool[oldpick]['body']):
        if row['body']:
            if cache['target_steps'].pop()!=len(history):
                raise RuntimeError('Property history diverged')
            cache['moves'] += 1
        else:
            cache['moves'] -= 1
            cache['target_steps'].append(len(history))
    u = row['commands']
    cache['follow'] = np.array(u[1]) if len(u)>1 else None
    bend = reach._routes(np.array(row['path'][:1]),observed,goal)[0]
    route = 'move' if row['body'] else ('detour' if len(u)>1 and bend>.010 else 'direct')
    h['learning'].update(reranked=pick!=before,changed=u[0]!=pool[before]['commands'][0])
    h.update(selected=pick,route=route,**{k:row[k] for k in ('body','q','risk','peak_mm')})
    plan.update(commands=u,predicted=row['path'],cost_m=row['cost_m'],sigma_mm=row['sigma_mm'])


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in (*robot.BLOCKS['ablate'][2],'explore'):
        raise ValueError('Unexpected V60 policy')
    result = base.decide(observed,goal,remaining,models,inferred,mode,history,factory=Strategy)
    if 'horizon' in result:
        h,cache = result['horizon'],models[2]
        old.rerank(result,observed,goal,remaining,cache,'full',history)
        pool = h['finalists']
        if pool:
            learner = cache['initial_budget' if mode=='noadapt' else 'adapted']
            scores = learn.infer(learner,observed,history[0][0],goal,remaining,pool)
            adjustment(pool,scores,observed,goal,remaining,mode)
        seed = [59059,remaining,*np.rint((goal+1.)*1e6).astype(int).tolist()]
        pick,prob = choose(pool,mode,seed)
        h['learning'].update(mode=mode,behavior_p=prob.tolist(),prior_pick=h['selected'])
        if pick is not None:
            commit(result,cache,pick,observed,goal,history)
    policy = servo.select(mode,len(history),result)
    result['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return result
