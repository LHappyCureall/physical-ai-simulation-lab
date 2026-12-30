"""Counterfactual continuations on historical V152 training starts. Reuse V152 for every subsequent decision."""
import os
from pathlib import Path
from time import perf_counter
import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from belief_lab.forks import options
from belief_lab import robot as old

ROOT = old.ROOT.parent/'steady'/'branches'
N = 12
FORKS = dict(second=1,third=2)
HOLDOUT = (5,7,10)


def schedule(which):
    k = FORKS[which]
    records = read(old.ROOT/'scores/paired.json')['cases']
    eligible = []
    for c in records:
        if c['split']!='high':
            continue
        i = c['case']
        log = read(old.ROOT/'paired/high'/f'full-{i:03d}.json')
        if len(log['actions'])<=k or options(log['plans'][k]) is None:
            continue
        # Ensure the fixed second stroke of third-push pairs passed preflight directly.
        if k==2 and len(log['plans'][1]['descent128']['checks'])!=1:
            continue
        eligible.append((i not in HOLDOUT,c['full']['success'],not c['v148']['success'],i))
    ids = [r[-1] for r in sorted(eligible)[:N]]
    if not set(HOLDOUT)<=set(ids) or len(ids)!=N:
        raise ValueError('Historical alternatives not available')
    return ids


def archived(split,case):
    path = old.ROOT/'paired'/split/f'full-{case:03d}.npz'
    with np.load(path) as z:
        n = int(z['ticks'][1])
        snap = {k[5:]:z[k] for k in z.files if k.startswith('snap_')}
        f = {k:list(z[k][:n+1]) for k in ('state','tcp','q')}
        f.update({k:list(z[k][:n]) for k in ('contact','paddle','phase','command_id','drive')})
        f.update({k:list(z[k][:2]) for k in ('ticks','observed','rgb','depth','burst_rgb','burst_depth')})
        f.update(actions=list(z['actions'][:1]),studio_ticks=[],ticks=[0,n])
        for k in z.files:
            if k.startswith(('servo_','aux_','pre_')) and k not in ('aux_K','aux_T'):
                f[k] = []
    return ((f,f['observed'][1]),snap)


def run(args):
    from belief_lab import arm,planner
    from .contact import episode
    from descent_lab.planner import commit
    split = args.split
    if args.studio or args.renders!=6 or digest(args.model)!=digest(old.MODEL):
        raise ValueError('Use six renders, no studio and V112 weights')
    which = os.environ['STEADY_FORK']
    k = FORKS[which]
    ids = schedule(which)[:args.count]
    layouts = old.protocol('paired')[2](split)
    models = planner.load_models(args.model)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = arm.FLOOR+arm.HEIGHT/2+.0001
    scan[:,6] = 1.
    b = arm.Bench(args.out,6,scan,old.arm_layout(split),layouts[0][2],False)
    arm.view.install(b)
    sha = b.calibrate(scan)
    planner.warmup(models,b.inferred,gpu=False)
    names = []
    for index,i in enumerate(ids):
        probe = archived(split,i)
        from focus_lab.score_trace import load
        prior,_ = load(old.ROOT/'paired'/split/f'full-{i:03d}',(split,i,'full'))
        for side in ([0,1] if index%2==0 else [1,0]):
            def branch(*inputs,**kw):
                begin = perf_counter()
                p = planner.plan(*inputs,**kw)
                x,goal,remaining = inputs[:3]
                if remaining==5-k:
                    choices = options(p)
                    if choices is None:
                        raise ValueError('Original alternative not reproduced')
                    pick = choices[side]
                    p['experiment'] = dict(choices=choices,assigned=pick,source=i,side=side,push=k+1)
                    if side:
                        commit(p,pick,x,goal,remaining,models[2],'full')
                p['planning_ms'] = (perf_counter()-begin)*1000
                return p
            names.append(episode(b,args.out,split,2*index+side,'full',*layouts[i],models,
                                    plan=branch,probe=probe,archive=prior if k==2 else None))
    arm._save(args.out/'manifest.json',dict(split=split,stage=which,ids=ids,scan_sha256=sha,recordings=names,
              isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),hz=240,
              base_mass_kg=b.nominal_mass.ravel()[b.order_bodies].tolist(),
              base_inertia_kg_m2=b.nominal_inertia[b.order_bodies].tolist()))
