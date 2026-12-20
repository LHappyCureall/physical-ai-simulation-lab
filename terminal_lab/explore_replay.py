"""Replay V55 decisions from RGB-D. Compare a round-2 restart only on logged actions."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from continual_lab.explore import Robust,choose
from discovery_lab import model,score
from object_lab.observations import digest
from passage_lab import planner,servo
from pose_lab.audit import read
from refine_lab.replay import episode
from unified_lab.arm_score import _scan,_scan_errors
from . import explore,robot


def cold_check(src,stem,cold):
    """Remove first-round experience. Keep actual actions and resulting observations fixed."""
    with np.load(src/(stem+'.npz'),allow_pickle=False) as z:
        obs,goal = z['observed'],z['goal']
    count,swaps,deltas = 0,0,[]
    for k,plan in enumerate(read(src/(stem+'.json'))['plans']):
        if not k or not plan['commands'] or plan['horizon']['body']!=0:
            continue
        saved = plan['exploration']
        h = dict(plan['horizon'],selected=saved['baseline'])
        pick,pool = choose(h,obs[k],goal,cold)
        count += len(pool)>1
        swaps += pick!=saved['selected']
        if len(pool)!=len(saved['candidates']):
            raise ValueError('The cold comparison must keep the feasible commands fixed')
        for a,b in zip(pool,saved['candidates']):
            if a['index']!=b['index']:
                raise ValueError('Candidate identity mismatch')
            deltas.append(a['logdet']-b['logdet'])
        if np.isfinite(obs[k+1,0]).all():
            cmd = np.asarray(plan['commands'][0])
            p = np.asarray(plan['predicted'][0])
            cold.update(model.features(obs[k],cmd,p),model.label(cmd,p,obs[k+1]))
    return count,swaps,deltas


def replay_stream(root,block,split,models):
    src = root/block/split
    agent,parent = explore.resume(root,block,split)
    schedule = dict(explore.schedule(block,split),updates_before=agent.model.count,parent=parent)
    meta = read(src/'manifest.json')
    if (read(src/'schedule.json')!=schedule or not meta.get('isaac')
            or any(meta[k]!=v for k,v in schedule.items())):
        raise ValueError('Wrong round, model or surface')
    for name in ('labels.json','weights.npz'):
        if digest(src/name)!=meta[Path(name).stem]:
            raise ValueError('Changed weights or observation log')
    hashes = {name+'.'+ext:digest(src/(name+'.'+ext))
              for name in meta['recordings'] for ext in ('npz','json')}
    if hashes!=meta['sources']:
        raise ValueError('Recording hash mismatch')
    scan = _scan(src/'scan.npz',meta['scan_sha256'])
    diagnostic = _scan_errors(scan[2],robot.arm_layout(split,block=block))
    mode = meta['mode']
    rows,cold,deltas = [],Robust(),[]
    choices = swaps = 0
    for i,layout in enumerate(robot.protocol(block)[2](split)):
        name = meta['recordings'][i]
        agent.begin(mode,i)
        n,frames = episode(src,name,models,scan,controller=agent,select_servo=servo.select)
        with np.load(src/(name+'.npz'),allow_pickle=False) as z:
            agent.finish(z['observed'][-1])
        row = score.measure(src,name,meta,mode,split,i,layout,scan)
        rows.append(dict(**row,decisions=n,servo_frames=frames))
        if block=='round2':
            j,k,d = cold_check(src,name,cold)
            choices += j
            swaps += k
            deltas.extend(d)
    if (meta['updates_after']!=agent.model.count or (mode=='test' and agent.feedback)
            or len(agent.feedback)!=len(read(src/'labels.json'))):
        raise ValueError('Label count or freeze mismatch')
    for a,b in zip(agent.feedback,read(src/'labels.json')):
        if a.keys()!=b.keys():
            raise ValueError('Unexpected label fields')
        for key in a:
            if a[key] is None or b[key] is None:
                if a[key] is not b[key]:
                    raise ValueError('Missing label')
            else:
                np.testing.assert_allclose(a[key],b[key],rtol=1.e-5,atol=1.e-8)
    with np.load(src/'weights.npz',allow_pickle=False) as z:
        for key,x in agent.model.snapshot().items():
            np.testing.assert_allclose(z[key],x,rtol=1.e-5,atol=1.e-8)
    detail = dict(prior=meta['updates_before'],after=meta['updates_after'],scan=diagnostic)
    if block=='round2':
        detail['restart'] = dict(choices=choices,different=swaps,candidates=len(deltas),
                                 mean_logdet_difference=float(np.mean(deltas)) if deltas else None)
    print(f"{block}/{split} checked, updates {detail['prior']} -> {detail['after']}",flush=True)
    return rows,detail


def audit(root):
    models = planner.load_models()
    planner.warmup(models,None,gpu=False)
    result = {}
    try:
        for block in explore.ORDER:
            details,records = {},[]
            for split in ('low','high'):
                rows,details[split] = replay_stream(root,block,split,models)
                records.extend(rows)
            result[block] = dict(streams=details,summary=score.summarize(records))
    finally:
        models[2]['engine'].close()
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path,nargs='?',default=robot.ROOT)
    print(json.dumps(audit(cli.parse_args().root),indent=2,allow_nan=False))
