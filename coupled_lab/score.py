"""V27–V28 blind forecasts, local windows, camera, tool contacts and Franka execution."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from implicit_lab.predict import inputs
from implicit_lab.score import average
from object_lab.check import validate
from object_lab.diagnostics import paired
from object_lab.model import identify,pack
from object_lab.score import save
from pose_lab.score import window,distance
from recursive_lab.pack import WEIGHTS
from spatial_lab import model as prior
from spatial_lab.score import impacts,summarize
from unified_lab.shapes import catalog,offsets
from . import predict,paddle

KEYS = (*predict.KEYS,predict.CONFIRM,'arm28test','local','vision','robot','decisions')


def dynamics(root,key):
    src = predict.source(root,key)
    meta = validate(src/'data',key)
    _,_,layout,_,z = inputs(src,key)
    with np.load(src/f'data/{key}.npz') as d:
        truth,pair = d['state'][:,12::12,:,:7],d['pair']
    first,second,events = window(pair),window(pair,True),impacts(pair)
    outputs,sha = {},{}
    follow = key==predict.CONFIRM
    for name in (('v25','adaptive') if follow else predict.METHODS):
        outputs[name],info = predict.archived(root,key,name,truth.shape)
        sha[name] = info['sha256']
    if follow:
        from recursive_lab.blend import blend
        from pose_lab.score import project
        from constrained_lab.separate import repair
        from object_lab.model import CENTER, WIDTH
        mass = CENTER[0]+WIDTH[0]*z[...,0].clip(-1.,1.)
        def repaired(x):
            return repair(project(x,layout),layout,mass)
        outputs['equal'] = repaired(average([outputs['adaptive'],outputs['v25']]))
        outputs['decay'] = repaired(blend(outputs['v25'],outputs['adaptive'],'24','24'))
    else:
        outputs['mean'] = average([outputs[n] for n in ('adaptive','control','analytic')])
    rows = {}
    for name,p in outputs.items():
        row = summarize(p,truth,layout,first,second,events,False)
        print(key,name,round(row['xyz_mm']['mean'],3),round(row['angle_deg']['mean'],3),
              round(row['impacts']['2']['angle_deg'],3),flush=True)
        rows[name] = row
    comparisons = {}
    pairs = [('v25','adaptive'),('scalar','block'),('block','adaptive'),
             ('control','adaptive'),('analytic','adaptive'),('v25','mean'),('adaptive','mean')]
    if follow:
        pairs = [('v25','adaptive'),('v25','equal'),('v25','decay'),('adaptive','decay')]
    for a,b in pairs:
        left,right = rows[a],rows[b]
        diff = {k:paired(left[k]['per_world'],right[k]['per_world']) for k in ('xyz_mm','angle_deg')}
        for n in right['impacts']:
            diff['impact_'+n+'_deg'] = paired(left['impacts'][n]['by_world_deg'],
                                               right['impacts'][n]['by_world_deg'])
        comparisons[a+'_vs_'+b] = diff
    return dict(capture=meta,archives=sha,methods=rows,paired=comparisons,repeat_worlds=len(second[0]))


def pushing(root):
    from recursive_lab.paddle import predict as old
    from implicit_lab.model import V23
    key = 'arm28test'
    meta = validate(root/'data',key)
    w = prior.load(WEIGHTS)
    z = identify(pack(root/'data',key)['p'],w,3)
    with np.load(root/f'data/{key}.npz') as d:
        layout = [offsets(catalog()[i]) for i in d['ids'][0]]
        s,cmd,truth,pair = d['state0'][...,:7],d['cmd'],d['state'][:,-1,:,:7],d['pair']
    hit = (pair>.001).any((1,2,3))
    def score(x):
        mm,angle = distance(x,truth)
        return dict(target_mm=float(mm[:,0].mean()),target_deg=float(angle[:,0].mean()),
                    neighbor_mm=float(mm[:,1:].mean()),target_per_world_mm=mm[:,0].tolist(),
                    target_per_world_deg=angle[:,0].tolist(),contact_target_mm=float(mm[hit,0].mean()),
                    contact_target_deg=float(angle[hit,0].mean()))
    rows = dict(v21=score(prior.push(s,cmd,layout,w,z,branches=False)[0][:,-1]),
                v23=score(old(s,cmd,layout,z,prior.load(V23),'residual')))
    for mode in ('analytic','scalar','block','control','adaptive'):
        ckpt = root/('control' if mode=='control' else 'model')/'weights.npz'
        net = None if mode=='analytic' else prior.load(ckpt)
        x = paddle.predict(s,cmd,layout,z,net,'adaptive' if mode in ('analytic','control') else mode)
        rows[mode] = score(x)
    comparison = {k:{f:paired(x['target_per_world_'+f],rows['adaptive']['target_per_world_'+f])
                      for f in ('mm','deg')} for k,x in rows.items() if k!='adaptive'}
    return dict(capture=meta,contact_worlds=int(hit.sum()),methods=rows,vs_adaptive=comparison)


def decisions(root):
    """Isolate the assignment cost and tail penalty on identical realized observations."""
    from .planner import legacy
    from pose_lab.audit import read
    rows = []
    for cohort in ('low','high'):
        for index in range(6):
            log = read(root/f'robot/{cohort}/joint-{index:03d}.json')
            for step,plan in enumerate(log['plans']):
                if 'coupled' not in plan:
                    continue
                a = plan['coupled']
                goal,cvar,joint,slack = (np.asarray(a[k]) for k in
                                         ('target_m','cvar_m','joint_m','slack_m'))
                queues = np.asarray(a['queues'])
                np.testing.assert_allclose(slack,np.maximum(cvar-legacy.LIMIT,0.))
                penalty = 1.2*slack
                picks = dict(target=int(goal.argmin()),risk_only=int((goal+penalty).argmin()),
                             placement_only=int((joint-penalty).argmin()),joint=int(joint.argmin()))
                if picks['joint']!=a['selected']:
                    raise ValueError('Action did not minimize recorded joint objective')
                row = dict(split=cohort,case=index,stroke=step+1)
                for k,i in picks.items():
                    diff = queues[i,0]-queues[picks['joint'],0]
                    row[k] = dict(index=i,changed_push=bool(abs(diff).max()>1.e-6),
                                  goal_mm=float(1000*goal[i]),cvar_mm=float(1000*cvar[i]))
                rows.append(row)
    totals = {}
    for name in ('target','risk_only','placement_only','joint'):
        totals[name] = dict(changes=sum(r[name]['changed_push'] for r in rows),
                            predicted_goal_mm=float(np.mean([r[name]['goal_mm'] for r in rows])),
                            cvar_mm=float(np.mean([r[name]['cvar_mm'] for r in rows])))
    return dict(observations=len(rows),comparison=totals,rows=rows)


def evaluate(root,key):
    torch.set_num_threads(1)
    if key in (*predict.KEYS,predict.CONFIRM):
        return dynamics(root,key)
    if key=='arm28test':
        return pushing(root)
    if key=='local':
        from . import local
        return local.evaluate(root)
    if key=='vision':
        from . import vision
        return vision.evaluate(root)
    if key=='decisions':
        return decisions(root)
    if key=='robot':
        from .arm_score import evaluate_both
        return evaluate_both(root/'robot',root/'model/weights.npz')
    raise ValueError(key)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--keys',nargs='+',choices=KEYS,default=KEYS)
    args = cli.parse_args()
    for key in args.keys:
        save(args.root/f'scores/{key}.json',evaluate(args.root,key))
        print(key,'complete',flush=True)
