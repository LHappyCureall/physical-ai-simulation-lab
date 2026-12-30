"""Counterfactual continuations on historical V148 training starts. Reuse V148 for every subsequent decision."""
from pathlib import Path
import json
import os
from time import perf_counter
import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from repeat_lab import robot as old

ROOT = old.ROOT.parent/'belief'/'forks'
N = 6


def options(p):
    """Maximize first-command endpoint separation among proposals that passed every veto."""
    d = p.get('descent128',{})
    idx = d.get('proposed')
    if idx is None:
        return None
    pool = p['horizon']['finalists']
    def cmd(j):
        return np.array(pool[j]['commands'][0][:4])
    candidates = [(np.linalg.norm(cmd(j)-cmd(idx)),j) for j,r in enumerate(d['rows'])
                  if r and not r['blocked'] and pool[j]['feasible'] and pool[j]['body']==pool[idx]['body']]
    distance,alt = max(candidates,default=(0,None))
    return [idx,alt] if distance>=.002 else None


def schedule(split):
    records = read(old.ROOT/'scores/paired.json')['cases']
    eligible = []
    for c in records:
        if c['split']!=split:
            continue
        source = c['case']
        log = read(old.ROOT/'paired'/split/f'full-{source:03d}.json')
        if len(log['actions'])<2 or options(log['plans'][1]) is None:
            continue
        eligible.append((c['full']['success'],source))
    return [i for _,i in sorted(eligible)[:N]]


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
    from repeat_lab import arm,planner
    from descent_lab.planner import commit
    split = args.split
    if args.studio or args.renders!=6 or digest(args.model)!=digest(old.MODEL):
        raise ValueError('Use six renders, no studio and V112 weights')
    ids = schedule(split)[:args.count]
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
        for side in ([0,1] if index%2==0 else [1,0]):
            def branch(*inputs,**kw):
                begin = perf_counter()
                p = planner.plan(*inputs,**kw)
                x,goal,remaining = inputs[:3]
                if remaining==4:
                    choices = options(p)
                    if choices is None:
                        raise ValueError('Original alternative not reproduced')
                    pick = choices[side]
                    p['experiment'] = dict(choices=choices,assigned=pick,source=i,side=side)
                    if side:
                        commit(p,pick,x,goal,remaining,models[2],'full')
                p['planning_ms'] = (perf_counter()-begin)*1000
                return p
            names.append(arm.episode(b,args.out,split,2*index+side,'full',*layouts[i],models,
                                    plan=branch,probe=probe))
    arm._save(args.out/'manifest.json',dict(split=split,ids=ids,scan_sha256=sha,recordings=names,
              isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),hz=240,
              base_mass_kg=b.nominal_mass.ravel()[b.order_bodies].tolist(),
              base_inertia_kg_m2=b.nominal_inertia[b.order_bodies].tolist()))
