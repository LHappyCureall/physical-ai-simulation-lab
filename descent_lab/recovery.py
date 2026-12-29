"""A deliberately narrow approach at Low 016. This is a component test only.

Reuse the original verified command as the initial approach instead of
letting the new ranking choose its preferred contact. Restore objects once,
not before the replacement. Every decision after approach uses live sensors.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from unified_lab.vision import estimate
from . import checkpoint,incident,planner,robot

ROOT = robot.ROOT/'example'


def prepared(obs,layout):
    log,z = checkpoint.source('low',16)
    goal = z['goal']
    p = deepcopy(log['plans'][4])
    p.pop('planning_ms')
    past = incident.history(log,z,4)
    cache = incident.weights()
    h = p['horizon']
    cache['target_steps'] = [0]+[k for k in range(1,5) if not log['plans'][k]['horizon']['body']]
    cache['moves'] = 5-len(cache['target_steps'])
    rows = incident.review(p,obs,layout,goal,cache,past)
    idx = h['selected']
    if (rows[idx]['blocked'] or np.linalg.norm(obs[:,:3]-z['observed'][4,:,:3],axis=1).max()>.002):
        raise ValueError('Cannot safely exercise this approach')
    initial = min((j for j,r in enumerate(rows) if r and not r['blocked']),key=lambda j:rows[j]['total_m'])
    for f,r in zip(h['finalists'],rows):
        if r:
            f['cost_m'] = r['total_m']
    p['descent128'] = dict(prior=idx,proposed=idx,selected=idx,checks=[],rows=rows,unforced=initial)
    planner.commit(p,idx,obs,goal,1,cache,'full')
    return p,(obs,goal,1,[None,None,cache],layout,'full',past)


def run(args):
    from time import perf_counter
    from object_lab.arm import PropertyBench
    from .arm import Approach, FLOOR, HEIGHT
    from .checkpoint import restore
    if not args.studio or args.renders!=6 or digest(args.model)!=digest(robot.MODEL):
        raise ValueError('Use --studio and the same V112 model')
    _,z = checkpoint.source('low',16)
    initial = z['state'][z['ticks'][4]]
    goal = z['goal']
    layout = robot.v124.arm_layout('low')
    props = robot.v124.protocol('paired')[2]('low')[16][2]
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = FLOOR+HEIGHT/2+.0001
    scan[:,6] = 1.
    bench = PropertyBench(args.out,6,scan,layout,props,True)
    scan_hash = bench.calibrate(scan)
    measured = bench.configure(initial[:,:7],goal,props)
    restore(bench,initial)
    trace = Approach(bench,True)
    obs = trace.measure()
    p,inputs = prepared(obs,bench.inferred)
    times = []
    def check(pose,tick,q):
        start = perf_counter()
        result = planner.preflight(p,pose,tick,*inputs,tcp=planner.encoder(q))
        times.append(1000.*(perf_counter()-start))
        return result
    trace.check = check
    from .arm import Withdrawn
    while p['commands']:
        try:
            trace.controlled(np.asarray(p['commands'][0]),obs,z['observed'][0],goal,
                             np.asarray(p['predicted'][0]),policy=planner.select_servo('full',4,p))
        except Withdrawn:
            continue
        trace.measure()
        break
    data = trace.save(args.out/'trial.npz',initial[:,:7],goal)
    record = dict(source='V124 low 016',push=5,independent=False,properties=measured,
                  scan=scan_hash,trial=digest(args.out/'trial.npz'),plan=p,check_ms=times)
    save(args.out/'trial.json',record)
    print('Preflight component exercise',len(times),'observations,',len(data['actions']),'pushes',flush=True)


def audit(root=ROOT,publish=False):
    from unified_lab.arm_score import _scan
    r = read(root/'trial.json')
    if digest(root/'trial.npz')!=r['trial'] or r['independent'] or r['push']!=5:
        raise ValueError('Unexpected practice trial')
    K,T,layout = _scan(root/'scan.npz',r['scan'])
    with np.load(root/'trial.npz',allow_pickle=False) as f:
        z = dict(f)
    src,old = checkpoint.source('low',16)
    np.testing.assert_allclose(z['state'][0],old['state'][old['ticks'][4]],atol=1.e-5,rtol=0.)
    obs = estimate(z['rgb'][0],z['depth'][0],K,T,layout,tabletop=True)
    p,args = prepared(obs,layout)
    checks = []
    for t,rgb,dep in zip(z['pre_ticks'],z['pre_rgb'],z['pre_depth'],strict=True):
        view = estimate(rgb,dep,K,T,layout,tabletop=True)
        if t!=200+428*len(checks):
            raise ValueError('Unexpected approach timing')
        stop = planner.preflight(p,view,int(t),*args,tcp=planner.encoder(z['q'][t]))
        rise = 1000.*(z['tcp'][t+72,2]-z['tcp'][t,2]) if stop else None
        if stop and rise<10.:
            raise ValueError('Retreat signal without a measured rise')
        checks.append(dict(rise_mm=rise,**p['descent128']['checks'][-1]))
    compare(p,r['plan'],'Preflight reconstruction')
    np.testing.assert_allclose(z['actions'],np.asarray(p['commands'][:1]).reshape(-1,5))
    if not checks or (p['commands'] and checks[-1]['retreat']):
        raise ValueError('Unverified action')
    start = old['state'][0,1:,:2].astype(float)
    peak = float(1000*np.linalg.norm(z['state'][:,1:,:2]-start,axis=2).max())
    miss = float(1000*np.linalg.norm(z['state'][-1,0,:2]-old['goal']))
    d = p['descent128']
    result = dict(checks=checks,original=d['prior'],unforced=d['unforced'],selected=d['selected'],
                  miss_mm=miss,peak_in_suffix_mm=peak,ticks=len(z['phase']),
                  studio_frames=len(z['studio_ticks']),source=r['trial'])
    output = root/'audit.json'
    if publish:
        if output.exists():
            raise FileExistsError(output)
        save(output,result)
    else:
        compare(result,read(output),'Example audit')
    print(result)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
