"""One-shot diagnostic on all eligible V88 planner stops, separate from the benchmark."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from budget_lab.branch import history
from drive_lab.sweep import run as execute,trial
from object_lab.observations import digest
from pose_lab.audit import compare,read
from reach_lab import contact
from stage_lab.access import geometry
from . import robot
from .promotion import assets


def grid(state,goal,layout):
    """An extra sweep of lateral contacts with short drives and geometric exclusions."""
    p = state[0,:2]
    d = goal-p
    dist = np.linalg.norm(d)
    if dist<=.0098:
        return np.empty((0,5))
    heading = np.arctan2(d[1],d[0])
    angles = np.arange(-99,100,9)
    turn = np.deg2rad(np.repeat(angles,7))
    offset = np.tile([0.,-.006,.006,-.016,.016,-.029,.029],len(angles))
    axis = np.stack((np.cos(turn+heading),np.sin(turn+heading)),1)
    forward = np.maximum(.005,dist*np.cos(turn))
    drive = np.r_[np.full(len(turn),.008),np.full(len(turn),.016),forward+.004,.73*forward+.003]
    rays,allowed = contact.rays(contact.frame(state,layout),p,np.tile(turn+heading,4),
                               np.tile(offset,4),drive.clip(max=.115),margin=.006)
    if not allowed.any():
        return np.empty((0,5))
    # Retain short strokes even when a straight long stroke has smaller nominal error.
    end = p+np.tile(axis,(4,1))*np.maximum(.002,drive-.003)[:,None]
    heuristic = np.linalg.norm(end-goal,axis=1)+.2*abs(np.tile(offset,4))
    heuristic += .8*np.maximum(0.,.075-np.linalg.norm(end[:,None]-state[None,1:,:2],axis=2).min(1))
    selected = []
    for group in np.arange(len(rays)).reshape(4,-1):
        ids = group[allowed[group]]
        for j in ids[np.argsort(heuristic[ids],kind='stable')]:
            if allowed[j]:
                selected.append(j)
                allowed &= np.linalg.norm(rays[:,:4]-rays[j,:4],axis=1)>.005
                if sum(k in group for k in selected)==5:
                    break
    return rays[selected]


def retry(history,pose,goal,layout,models,*,continuation=False):
    """Repeat the contact search once. No physical labels are available here."""
    from . import planner
    from .search import Strategy

    class Rescue(Strategy):
        def initial(self,geometry,cache,cap):
            u = grid(self.s,self.g,self.layout)
            self.stats = dict(rescue=len(u))
            return u,np.zeros(len(u),int)

        def reviews(self,cap,depth):
            return 5 if depth==1 else 2

        def children(self,*args):
            return None

    left = 5-len(history)
    plan = planner.base.decide(pose,goal,left,models,layout,'full',history,factory=Rescue)
    if not plan.get('commands'):
        return dict(commands=[],reason=plan['reason'])
    planner.previous.rerank(plan,pose,goal,left,models[2],'full',history)
    pool = plan['horizon']['finalists']
    planner.rank(pool,models[2],pose,history[0][0],goal,left,'full',plan['estimated_friction'],
                 plan['estimated_mass'],history[-1][3],layout)
    pick,_ = planner.budget.choose(pool,'full',[88090,left])
    f = pool[pick]
    cmd = f['commands'][0]
    gap_ok = contact.screen(contact.frame(pose,layout),np.array([cmd]),.006)[0]
    miss = float(np.linalg.norm(np.array(f['path'][0][0][:2])-goal))
    if not f['feasible'] or f['peak_mm']>20.:
        raise ValueError('The displacement veto was not respected')
    flags = []
    if not gap_ok:
        flags.append('descent')
    if miss>=np.linalg.norm(pose[0,:2]-goal)-.001:
        flags.append('little progress')
    if left==4 and f['hazard']>.20:
        flags.append('early risk')
    extra = {}
    if continuation and not flags:
        if len(f['commands'])!=1 or f['body']!=0:
            raise ValueError('Expected a single target stroke')
        # Expose only the inputs used by the servo and by the next planning call.
        recovery = dict(commands=[cmd],predicted=f['path'][:1],sigma_mm=f['sigma_mm'],
                        horizon=dict(body=0,selected=0,stage=plan['horizon']['stage'],
                                     finalists=[dict(raw_peaks_mm=f['raw_peaks_mm'])]))
        policy = planner.servo.select('full',len(history),recovery)
        recovery['requested_hz'] = 7.5 if policy is planner.servo.Sparse else 15.
        extra['recovery'] = recovery
    return dict(**extra,commands=[] if flags else [cmd],reason=', '.join(flags) or 'issued',
                forecast_mm=1000.*miss,peak_mm=f['peak_mm'],risk=f['hazard'],
                candidates=plan['horizon']['rescue'],verified=len(pool))


def schedule(root,split,*,continuation=False):
    from . import planner
    src = root/'paired'/split
    inferred = geometry(src)
    meta = read(src/'manifest.json')
    if meta['model_sha256']!=digest(robot.MODEL) or (src/'complete.txt').read_text().strip()!='OK':
        raise ValueError('Unfinished primary study')
    rows = []
    models = planner.load_models()
    planner.warmup(models,inferred,gpu=False)
    try:
        for i in range(robot.BLOCKS['paired'][1]):
            stem = src/f'full-{i:03d}'
            log = read(stem.with_suffix('.json'))
            plans = log['plans']
            k = len(log['actions'])
            if (log['status']!='planner stop' or not 1<=k<5 or len(plans)!=k+1
                    or plans[k].get('reason') not in ('no admissible contact',
                                                     'no verified trajectory within drift limit')):
                continue
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                data = {key:z[key] for key in ('ticks','paddle','observed','actions','goal')}
            events = history(models[2],data,plans,k)
            pose,goal = data['observed'][k],data['goal']
            start = perf_counter()
            result = retry(events,pose,goal,inferred,models,continuation=continuation)
            duration = (perf_counter()-start)*1000.
            axis = goal-pose[0,:2]
            rows.append(dict(case=i,at=k,tag=f'retry-{i:03d}',order=[0] if result['commands'] else [],
                             direction=(axis/np.linalg.norm(axis)).tolist(),original_ms=plans[k]['planning_ms'],
                             retry_ms=duration,hashes=[digest(stem.with_suffix(e)) for e in ('.npz','.json')],
                             **result))
    finally:
        models[2]['engine'].close()
    return dict(split=split,rows=rows,models=assets(),source_scan=meta['scan_sha256'])


def run(args):
    execute(args,robot=robot,schedule=schedule)


def audit(root,publish=False):
    from object_lab.arm_score import _physical_readback
    from object_lab.score import save
    from unified_lab.arm_score import _scan
    target = root/'retry/results.json'
    if publish and target.exists():
        raise FileExistsError(target)
    cases = []
    for split in robot.FAMILIES:
        folder = root/'retry'/split
        if (folder/'complete.txt').read_text().strip()!='OK':
            raise ValueError('Missing retry run')
        log = read(folder/'schedule.json')
        design = schedule(root,split)
        for actual,expected in zip(log['rows'],design['rows'],strict=True):
            if not np.isfinite(actual['retry_ms']) or actual['retry_ms']<=0.:
                raise ValueError('Invalid search time')
            expected['retry_ms'] = actual['retry_ms']
        compare(design,log,'Restored retry selection')
        meta = read(folder/'manifest.json')
        if (meta['split']!=split or meta['hz']!=240
                or len(meta['records'])!=sum(bool(r['order']) for r in log['rows'])):
            raise ValueError('Wrong physical retry count')
        _scan(folder/'scan.npz',meta['scan_sha256'])
        marks = iter(meta['records'])
        layouts = robot.protocol('paired')[2](split)
        for r in log['rows']:
            i = r['case']
            with np.load(root/f'paired/{split}/full-{i:03d}.npz',allow_pickle=False) as z:
                archive = {k:z[k] for k in ('ticks','state','q','tcp','goal')}
            state = archive['state']
            goal = archive['goal']
            start = float(1000.*np.linalg.norm(state[-1,0,:2]-goal))
            drift = float(1000.*np.linalg.norm(state[:,1:,:2].astype(float)-state[0,1:,:2],axis=2).max())
            outcome = dict(split=split,case=i,push=r['at']+1,before_mm=start,prior_drift_mm=drift,
                           eligible=drift<=20. and start>10.,reason=r['reason'],executed=bool(r['order']),
                           retry_ms=r['retry_ms'],combined_ms=r['retry_ms']+r['original_ms'])
            if r['order']:
                record = next(marks)
                name = r['tag']+'-0.npz'
                if record['file']!=name or record['sha256']!=digest(folder/name):
                    raise ValueError('Substituted replay')
                _physical_readback(meta,record['properties'],layouts[i][2])
                with np.load(folder/name,allow_pickle=False) as z:
                    shot = trial(z,archive,r,0)
                    end = float(1000.*np.linalg.norm(z['state'][-1,0,:2]-goal))
                outcome.update(**shot,final_mm=end,closer=end<start,success=end<=10. and not shot['breach'])
            cases.append(outcome)
    shots = [r for r in cases if r['executed']]
    result = dict(cases=cases,attempts=len(cases),executed=len(shots),
                  closer=sum(r['closer'] for r in shots),breaches=sum(r['breach'] for r in shots),
                  new_passes=sum(r['eligible'] and r['success'] for r in shots),
                  combined_p95_ms=float(np.percentile([r['combined_ms'] for r in cases],95)) if cases else None)
    if publish:
        save(target,result)
    else:
        compare(result,read(target),'One-shot recovery')
    print({k:v for k,v in result.items() if k!='cases'})


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
