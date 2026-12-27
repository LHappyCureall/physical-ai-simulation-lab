"""V97–100. Replan from RGB-D after an execution-trained second-push search."""
import numpy as np

from continual_lab import response
from lateral_lab import learn as late, planner as lateral
from lateral_lab.actions import Strategy
from passage_lab import planner as base, servo
from . import learn,robot,spin

warmup = base.warmup


def load_models(path=robot.MODEL):
    models = base.load_models(robot.POLICY)
    models[2].update(spin=spin.load(robot.WORLD),endgame=late.load(robot.SEED),
                     guide=response.load(robot.TERMINAL)['full'],second=learn.load(path))
    return models


def exposure(pool,origin,goal):
    """Joint goal-disk cost and whole-path drift reserve. Return meters."""
    along,across = late.frame(origin,goal)
    axes = np.stack((along,across),axis=1)
    end = np.array([row['path'][-1][0][:2] for row in pool])
    first = np.array([row['path'][0][0][:2] for row in pool])
    miss = abs((end-goal)@axes)
    # Both errors consume the same 10 mm disk. Preserve 2 mm for execution noise.
    spare = np.sqrt(np.maximum(.008**2-np.minimum(miss,.008)**2,0.))
    excess = np.maximum(miss-spare[:,::-1],0.)
    # Limit lateral detours more gently if they preserve an open lane.
    offset = abs((first-goal)@across)
    geometry = np.minimum(.005,.18*excess[:,0]+.22*excess[:,1]+.06*np.maximum(offset-.010,0.))
    peak = np.array([p['peak_mm'] for p in pool])*.001
    spread = np.array([p['sigma_mm'] for p in pool])*.001
    # Reserve extra clearance for an uncertain first contact. Hard feasibility
    # still comes from all material hypotheses, independent of this fee.
    pressure = np.maximum(peak+.30*np.minimum(spread,.010)-.015,0.)
    spill = np.minimum(.006,pressure*(.46+.25*np.minimum(geometry/.005,1.)))
    return np.column_stack((geometry,spill))


def separated(pool,rows,base_costs):
    """Proof for skipping V98. Its clipped fee cannot bridge a gap above 2 mm.

    Check the deployed ranking, the pre-joint ranking and both fee ablations
    so that the logged fixed-pool decisions remain valid under rescoring.
    """
    possibilities = []
    for f,r,base_cost in zip(pool,rows,base_costs,strict=True):
        if f['feasible']:
            joint = r['joint_m']+r['geometry_m']+r['spill_m']
            value = r['value_m']
            possibilities.append((base_cost,base_cost+joint+value,base_cost+value,base_cost+joint))
    if len(possibilities)<2:
        return False
    first,second = np.sort(possibilities,axis=0)[:2]
    return bool(np.all(second-first>.00200000001))


def revise(result,observed,origin,goal,remaining,mode,cache,impulse,layout,*,forecast=spin.forecast):
    """Record both rankings. The selected branch receives fresh feedback at the next step."""
    skip = mode=='nosecond' and remaining==4
    h = result['horizon']
    pool = h['finalists']
    valid = [i for i,f in enumerate(pool) if f['feasible']]
    fees,forecasts = learn.predict(cache['second'],pool,observed,origin,goal,remaining,
                                  result['estimated_friction'],result['estimated_mass'],diagnostics=True)
    costs = exposure(pool,origin,goal)
    rows = []
    for j,f in enumerate(pool):
        use_joint = mode!='nojoint' and not skip
        fields = dict(joint_m=float(fees[j,0]) if use_joint else 0.,
                      value_m=0. if skip or mode=='nolearn' else float(fees[j,1]),
                      geometry_m=float(costs[j,0]) if use_joint else 0.,
                      spill_m=float(costs[j,1]) if use_joint else 0.)
        rows.append(dict(**fields,forecast=None if forecasts is None else forecasts[j].tolist()))
    # Score the inexpensive heads first. Cache the unmodified V46 costs.
    lateral.rescore(result,observed,origin,goal,remaining,'noworld',cache,impulse,layout)
    previous = h['lateral']
    use = len(valid)>1 and mode!='noworld' and not skip
    shortcut = use and separated(pool,rows,[f['cost_m'] for f in pool])
    if mode!='noworld' and not skip and not shortcut:
        previous['mode'] = 'full'
        risk = lateral.rotation(cache,pool,observed,goal,result['estimated_friction'],
                                result['estimated_mass'],impulse,layout,forecast=forecast)
        for j,(cost,radius,prob) in risk.items():
            if abs(cost)>.001:
                raise ValueError('Angular fee exceeds its decision bound')
            pool[j]['cost_m'] += cost
            previous['rows'][j].update(world_m=cost,radius_deg=radius,tail_prob=prob,
                                       total_m=pool[j]['cost_m'])
    prior = min(valid,key=lambda j:pool[j]['cost_m'])
    for f,r in zip(pool,rows,strict=True):
        f['cost_m'] += r['joint_m']+r['value_m']+r['geometry_m']+r['spill_m']
        if not np.isfinite(f['cost_m']):
            raise ValueError('Invalid branch price')
        r['total_m'] = f['cost_m']
    h['tandem'] = dict(prior=prior,mode=mode,rows=rows,world_skipped=shortcut)
    lateral.select(result,observed,goal,remaining,cache)


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode=='v46':
        return base.plan(observed,goal,remaining,models,inferred,'full',history)
    if mode not in robot.BLOCKS['ablate'][2]:
        raise ValueError('Unknown unified policy')
    # Keep the proposal population identical to V96, including verified moves of
    # the neighbor. Only push three onward adds the V94 directional generator.
    result = base.decide(observed,goal,remaining,models,inferred,'full',history,
                         factory=Strategy if len(history)>=2 else None)
    if history and result['commands']:
        revise(result,observed,history[0][0],goal,remaining,mode,models[2],history[-1][3],inferred)
    policy = servo.select('full',len(history),result)
    result['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    return result
