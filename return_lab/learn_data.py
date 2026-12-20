"""V46 replay, retaining a strict boundary between execution labels and model branches."""
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from passage_lab import policy as v45, robot
from pose_lab.audit import read
from steer_lab import viability
from unified_lab.arm_score import _scan
from . import learn


ROOT = Path(__file__).resolve().parents[1]/'reference/passage'
PARTS = ('train','validation','test')
SEED = 47063


def base():
    prior = v45.load()
    scale,bias = prior['calibration']
    return dict(base_mean=prior['mean'], base_std=prior['std'],
                base_w=prior['w']*scale, base_b=prior['b']*scale+bias)


def partition(block, split):
    """Randomize by block and friction. Balance sides in the main paired study."""
    n = robot.BLOCKS[block][1]
    rng = np.random.default_rng(SEED+100*(block == 'ablate')+(split == 'high'))
    if block == 'paired':
        labels = np.repeat([0,1,2],[16,4,6])
        return np.column_stack([rng.permutation(labels),rng.permutation(labels)]).ravel()
    return rng.permutation(np.repeat([0,1,2],[n-2,1,1]))


def alternatives(finalists, command):
    """One best feasible continuation per distinct unexecuted first command."""
    choices = {}
    for i,f in enumerate(finalists):
        key = tuple(f['commands'][0])
        if not f['feasible'] or key == tuple(command):
            continue
        if key not in choices or f['cost_m'] < finalists[choices[key]]['cost_m']:
            choices[key] = i
    return list(choices.values())


def continuation(f, remaining, reset, goal, layout, teacher, prior_short):
    """A soft model target from an archived rollout, never an observed outcome."""
    path = np.asarray(f['path'])
    spare = remaining-len(path)
    hit = np.clip(f['predicted_hit_mass'],0.,1.)
    if spare < 0 or f['peak_mm'] > 20.:
        raise ValueError('Invalid queue for continuation')
    if spare:
        q = viability.predict(teacher,path[-1:],reset,goal,layout,spare)[0]
        joint = hit+(1.-hit)*.75*q
        return [joint, (1.-joint)*prior_short]
    axis = goal-reset[0,:2]
    along = (goal-path[-1,0,:2])@axis/max(np.linalg.norm(axis),1.e-9)
    short = np.clip(.5+(along-.010)/.008,0.,1.)
    return [hit, (1.-hit)*short]


def replay(src, stem, pose, goal, layout, teacher, prior):
    file = src/stem
    plans = read(file.with_suffix('.json'))['plans']
    with np.load(file.with_suffix('.npz'),allow_pickle=False) as z:
        np.testing.assert_allclose(z['initial'],pose,atol=1.e-7,rtol=0.)
        np.testing.assert_allclose(z['goal'],goal,atol=1.e-7,rtol=0.)
        state,t = z['state'].astype(float),z['ticks']
        obs,actions = z['observed'],z['actions']
    axis = goal-state[0,0,:2]
    error = goal-state[-1,0,:2]
    peak = np.maximum.accumulate(np.linalg.norm(state[:,1:,:2]-state[:1,1:,:2],axis=-1).max(1))
    success = np.linalg.norm(error) <= .010 and peak[-1] <= .020
    short = error@axis/np.linalg.norm(axis) > .010
    rows = []
    for k in range(1,len(actions)):
        if peak[t[k]] > .020:
            continue
        remaining = robot.BUDGET-k
        plan = plans[k]
        cmd = actions[k]
        np.testing.assert_array_equal(plan['commands'][0],cmd)
        finalists = plan.get('horizon',{}).get('finalists',[])
        alt = alternatives(finalists,cmd)
        commands = np.array([cmd]+[finalists[j]['commands'][0] for j in alt])
        forecasts = np.array([plan['predicted'][0]]+[finalists[j]['path'][0] for j in alt])
        body = v45.features(obs[k],obs[0],goal,commands,forecasts,layout,remaining)
        x = learn.embed(prior,body,learn.progress(obs[k],obs[0],goal))
        rows.append(dict(stroke=k, finalist=-1, x=x[0], y=np.array([success,short],float), weight=1.))
        for i,j in enumerate(alt,1):
            short_prior = 1./(1.+np.exp(-x[i,v45.WIDTH+1]))
            y = continuation(finalists[j],remaining,obs[0],goal,layout,teacher,short_prior)
            rows.append(dict(stroke=k,finalist=j,x=x[i],y=np.array(y),
                             weight=(.10 if success else .35)/len(alt)))
    return rows,dict(success=bool(success),undershoot=bool(short))


def collect():
    prior, teacher = base(), viability.load(robot.VIABILITY)
    rows, episodes, sources, seen = [],[],{},set()
    for block in robot.BLOCKS:
        modes,_,source = robot.protocol(block)
        for split in ('low','high'):
            src = ROOT/block/split
            meta = read(src/'manifest.json')
            layout = _scan(src/'scan.npz',meta['scan_sha256'])[2]
            parts = partition(block,split)
            for path in [src/'manifest.json',src/'scan.npz']:
                sources[path.relative_to(ROOT).as_posix()] = digest(path)
            if (meta['model_sha256'] != digest(v45.DEFAULT)
                    or meta['viability_sha256'] != digest(robot.VIABILITY)):
                raise ValueError('Checkpoint mismatch')
            for i,(initial,goal,_) in enumerate(source(split)):
                group = len(seen)
                key = tuple(np.round(np.r_[initial[:,:2].ravel(),goal],7))
                if key in seen:
                    raise ValueError('Repeated layout')
                seen.add(key)
                for mode in modes:
                    stem = f'{mode}-{i:03d}'
                    for ext in ('.npz','.json'):
                        path = src/(stem+ext)
                        sources[path.relative_to(ROOT).as_posix()] = digest(path)
                    samples, record = replay(src,stem,initial,goal,layout,teacher,prior)
                    rows.extend(dict(r,part=parts[i],group=group,episode=len(episodes)) for r in samples)
                    episodes.append(dict(name=f'{block}/{split}/{stem}',group=group,
                                         part=PARTS[parts[i]],**record))
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}, dict(
        split_seed=SEED,sources=sources,episodes=episodes)
