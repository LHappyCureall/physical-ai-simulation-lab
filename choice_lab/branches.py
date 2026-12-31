import os
"""Counterfactual continuations on historical V156 training starts. Reuse V156 for every subsequent decision."""
from pathlib import Path
from time import perf_counter
import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from belief_lab.forks import options
from steady_lab import robot as old

ROOT = old.ROOT.parent/'choice'/'branches'
FAMILIES = old.FAMILIES
REPEATS = 4


def schedule(split):
    if split not in FAMILIES:
        raise ValueError('Unknown training scene')
    ids = []
    for i in range(27):
        log = read(old.ROOT/'paired'/split/f'full-{i:03d}.json')
        if (len(log['actions'])>=3 and options(log['plans'][2]) is not None
                and len(log['plans'][1]['descent128']['checks'])==1):
            ids.append(i)
    return ids


def jobs(split):
    ids = schedule(split)
    # Repeat both interventions with new camera streams in the opposite order.
    return [(i,0) for i in ids]+[(i,1) for i in ids[:REPEATS]]


def order(index,source,repeat):
    return [0,1] if (source+repeat)%2==0 else [1,0]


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
    from steady_lab import arm,planner
    from .contact import episode
    from descent_lab.planner import commit
    split = args.split
    if args.studio or args.renders!=6 or digest(args.model)!=digest(old.MODEL):
        raise ValueError('Use six renders, no studio and V112 weights')
    k = 2
    ids = jobs(split)[:args.count]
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
    for index,(i,repeat) in enumerate(ids):
        probe = archived(split,i)
        from focus_lab.score_trace import load
        prior,_ = load(old.ROOT/'paired'/split/f'full-{i:03d}',(split,i,'full'))
        for side in order(index,i,repeat):
            def branch(*inputs,**kw):
                begin = perf_counter()
                p = planner.plan(*inputs,**kw)
                x,goal,remaining = inputs[:3]
                if remaining==5-k:
                    choices = options(p)
                    if choices is None:
                        raise ValueError('Original alternative not reproduced')
                    pick = choices[side]
                    p['experiment'] = dict(choices=choices,assigned=pick,source=i,repeat=repeat,side=side,push=k+1)
                    if side:
                        commit(p,pick,x,goal,remaining,models[2],'full')
                p['planning_ms'] = (perf_counter()-begin)*1000
                return p
            names.append(episode(b,args.out,split,2*index+side,'full',*layouts[i],models,
                                    plan=branch,probe=probe,archive=prior if k==2 else None))
    arm._save(args.out/'manifest.json',dict(split=split,stage="third",ids=ids,scan_sha256=sha,recordings=names,
              isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),hz=240,
              base_mass_kg=b.nominal_mass.ravel()[b.order_bodies].tolist(),
              base_inertia_kg_m2=b.nominal_inertia[b.order_bodies].tolist()))
