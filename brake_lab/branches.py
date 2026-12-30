"""V143. Replay failures with a shortened second stroke and V140 continuation."""
from argparse import ArgumentParser
from pathlib import Path
import os
import numpy as np

from phase_lab import robot
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare

ROOT = robot.ROOT.parent/'brake/branches'
OFFSETS = dict(center=0.,short=-10.,brake=-20.)


def variant(cmd,mm):
    x = np.array(cmd,dtype=float,copy=True)
    u = x[2:4]-x[:2]
    if x.shape!=(5,) or not np.isfinite(x).all() or np.linalg.norm(u)<.001 or x[4]<=0 or not -20.<=mm<=0. or np.linalg.norm(u)+mm*.001<.005:
        raise ValueError('Invalid intervention')
    x[2:4] += .001*mm*u/np.linalg.norm(u)
    return x


def schedule(split):
    rows = read(robot.ROOT/'scores/paired.json')['cases']
    def eligible(c):
        b=c['full']
        if len(b['actions'])<2 or len(b['searches'][0]['descent128']['checks'])!=1:
            return False
        a=np.asarray(b['actions'][1])
        return (not b['success'] and b['strokes'][0]['cumulative_peak_mm']<=20. and
                np.linalg.norm(a[:2]-a[2:4])>.030)
    def priority(c):
        r=c['full']
        return (r['strokes'][1]['cumulative_peak_mm']<=20., r['peak_mm']<=20.,
                -r['strokes'][1]['cumulative_peak_mm'], c['case'])
    pool=[c for c in rows if c['split']==split and eligible(c)]
    if len(pool)<5:
        raise ValueError('Not enough failed second pushes')
    return [c['case'] for c in sorted(pool,key=priority)[:5]]


def source(split,index):
    stem = robot.ROOT/'paired'/split/f'full-{index:03d}'
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as f:
        z = {k:f[k] for k in ('state','q','ticks','observed','actions','goal','rgb','depth')}
    return z,read(stem.with_suffix('.json')),[digest(stem.with_suffix(ext)) for ext in ('.npz','.json')]


def execute(bench,out,s,i,k,mode,models,props,data):
    from focus_lab.arm import Active,restore,Withdrawn
    from phase_lab import planner
    z,log,hashes = data
    tick = int(z['ticks'][1])
    state = z['state'][tick].copy()
    goal = z['goal']
    measured = bench.configure(state[:,:7],goal,props)
    restore(bench,state)
    # The historical parked q is measured. Standardize unrecorded drive targets and rates.
    bench.q = z['q'][tick].astype(float)
    bench.cmd[0,bench.order] = bench.q
    bench.arm.set_dof_positions(bench.cmd.copy(),bench.idx)
    bench.arm.set_dof_velocities(np.zeros_like(bench.cmd),bench.idx)
    bench.arm.set_dof_position_targets(bench.cmd.copy(),bench.idx)
    trace = Active(bench,False,'full')
    f = trace.frames
    np.testing.assert_allclose(f['state'][0],state,atol=1.e-5,rtol=0.)
    np.testing.assert_allclose(f['q'][0],bench.q,atol=1.e-5,rtol=0.)
    for key in ('rgb','depth','observed'):
        f[key].append(z[key][1].copy())
    f['ticks'].append(0)
    history = []
    for j in range(1):
        planner.plan(z['observed'][j].copy(),goal.copy(),5-j,models,bench.inferred,'full',list(history))
        history.append((z['observed'][j],z['actions'][j],z['observed'][j+1],log['hand_impulse_Ns'][j]))
    obs = f['observed'][0]
    request = variant(z['actions'][1],OFFSETS[mode])
    plans = []
    status = 'budget'
    for j in range(1,5):
        if not np.isfinite(obs).all():
            status = 'lost pose'
            break
        start = f['ticks'][-1]
        inputs = (obs.copy(),goal.copy(),5-j,models,bench.inferred,'full',list(history))
        choice = planner.plan(*inputs)
        if j==1:
            # Keep the historical contact start, servo prediction and route. The end offset
            # is an experimental intervention, outside the original queue verification.
            from copy import deepcopy
            choice = deepcopy(log['plans'][1])
            choice['descent128']['checks'] = []
            choice['commands'][0] = request.tolist()
            choice.pop('planning_ms',None)
            planner.commit(choice,choice['horizon']['selected'],obs,goal,4,models[2],'full')
            choice['commands'] = deepcopy(choice['commands'])
            choice['commands'][0] = request.tolist()
        plans.append(choice)
        def inspect(pose,t,q):
            return planner.preflight(choice,pose,t,*inputs,tcp=planner.encoder(q))
        trace.check = inspect if 'descent128' in choice else None
        while choice['commands']:
            cmd = np.array(choice['commands'][0],dtype=float)
            policy = planner.select_servo('full',j,choice)
            try:
                if policy is None:
                    trace.stroke(cmd)
                else:
                    trace.controlled(cmd,obs,z['observed'][0],goal,np.array(choice['predicted'][0]),policy=policy)
                break
            except Withdrawn:
                continue
        else:
            status = 'planner stop'
            break
        after = trace.measure()
        history.append((obs,cmd,after,float(np.sum(f['paddle'][start:],dtype=float))))
        obs = after
    name = f'{mode}-{k:03d}'
    trace.finish()
    raw = trace.save(out/(name+'.npz'),state[:,:7],goal)
    save(out/(name+'.json'),dict(source=i,case=k,split=s,mode=mode,source_hashes=hashes,
         prefix=1,offset_mm=OFFSETS[mode],request=request.tolist(),properties=measured,
         status=status,plans=plans,ticks=raw['ticks'].tolist(),actions=raw['actions'].tolist()))
    print(f'[Branch] {s} {name} from {i} {status} | {len(raw["actions"])} strokes',flush=True)
    return name


def run(args):
    from focus_lab.arm import PropertyBench,FLOOR,HEIGHT,view
    from phase_lab import planner
    if tuple(args.modes)!=tuple(OFFSETS) or args.studio or args.renders!=6 or digest(args.model)!=digest(robot.MODEL):
        raise ValueError('Expected all physical interventions')
    s = args.split
    roster = schedule(s)[:args.count]
    props = robot.protocol('paired')[2](s)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = FLOOR+HEIGHT/2+.0001
    scan[:,6] = 1.
    bench = PropertyBench(args.out,6,scan,robot.arm_layout(s),props[0][2],False)
    view.install(bench)
    sha = bench.calibrate(scan)
    models = planner.load_models()
    planner.warmup(models,bench.inferred,gpu=False)
    names = []
    for k,i in enumerate(roster):
        data = source(s,i)
        for mode in tuple(OFFSETS)[k%3:]+tuple(OFFSETS)[:k%3]:
            names.append(execute(bench,args.out,s,i,k,mode,models,props[i][2],data))
    save(args.out/'manifest.json',dict(split=s,recordings=names,sources=roster,scan_sha256=sha,
         hz=240,offsets=OFFSETS,block='branches',model_sha256=digest(args.model),
         isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip()))


def endpoint(xy,goal,peak):
    miss = float(1000.*np.linalg.norm(xy-goal))
    return dict(miss_mm=miss,peak_mm=float(peak),success=bool(miss<=10. and peak<=20.))


def audit_case(folder,k,i):
    s = folder.name
    z,old,hashes = source(s,i)
    t = int(z['ticks'][1])
    state = z['state'][t].astype(float)
    origin = z['state'][0,1:,:2].astype(float)
    peak0 = float(np.linalg.norm(z['state'][:t+1,1:,:2]-origin,axis=-1).max()*1000.)
    row = dict(split=s,case=k,source=i,prefix_tick=t,prefix_peak_mm=peak0)
    for mode,mm in OFFSETS.items():
        stem = folder/f'{mode}-{k:03d}'
        log = read(stem.with_suffix('.json'))
        if (log['split'],log['case'],log['source'],log['mode'],log['source_hashes'],log['offset_mm'])!=(
                s,k,i,mode,hashes,mm):
            raise ValueError('Wrong source or intervention')
        req = variant(z['actions'][1],mm)
        np.testing.assert_array_equal(req,log['request'])
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as f:
            x,q,a,ticks = (f[key] for key in ('state','q','actions','ticks'))
            if (x.shape!=(len(f['phase'])+1,3,13) or q.shape!=(len(x),9)
                    or not np.isfinite(x).all() or not np.isfinite(q).all()
                    or not 0<=len(a)<=4 or not np.all(np.diff(ticks)>0)
                    or ticks[0]!=0 or ticks[-1]>=len(x) or len(ticks)!=len(a)+1 or int(f['hz'])!=240):
                raise ValueError('Invalid branch clock or nonfinite trajectory')
            np.testing.assert_array_equal(f['goal'],z['goal'])
            np.testing.assert_array_equal(f['observed'][0],z['observed'][1])
            np.testing.assert_array_equal(f['rgb'][0],z['rgb'][1])
            np.testing.assert_array_equal(f['depth'][0],z['depth'][1])
            np.testing.assert_allclose(x[0],state,rtol=0.,atol=1.e-5)
            np.testing.assert_allclose(q[0],z['q'][t],rtol=0.,atol=1.e-5)
            np.testing.assert_array_equal(ticks,log['ticks'])
            checks = log['plans'][0]['descent128']['checks']
            for j,cmd in enumerate(a):
                np.testing.assert_array_equal(cmd,log['actions'][j])
                np.testing.assert_array_equal(cmd,log['plans'][j]['commands'][0])
            applied = bool(len(a) and checks and not checks[0]['retreat'] and np.array_equal(a[0],req))
            if checks and not checks[0]['retreat'] and not applied:
                raise ValueError('First command was changed')
            drift = np.linalg.norm(x[:,1:,:2].astype(float)-origin,axis=-1)*1000.
            end = endpoint(x[-1,0,:2].astype(float),z['goal'],max(peak0,drift.max()))
            row[mode] = dict(**end,applied=applied,status=log['status'],strokes=1+len(a),
                             restore_max_abs=float(abs(x[0]-state).max()),
                             joint_max_rad=float(abs(q[0]-z['q'][t]).max()),ticks=len(x)-1,
                             second_xy=x[ticks[1],0,:2].tolist() if applied else None)
    row['eligible'] = all(row[m]['applied'] for m in OFFSETS)
    return row


def audit(root=ROOT,publish=False):
    rows,files = [],{}
    for s in robot.FAMILIES:
        folder = root/s
        roster = schedule(s)
        meta = read(folder/'manifest.json')
        names = {f'{m}-{k:03d}' for k in range(len(roster)) for m in OFFSETS}
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists() or
            (meta['split'],meta['block'],meta['hz'],meta['offsets'],meta['sources'])!=(
                s,'branches',240,OFFSETS,roster) or set(meta['recordings'])!=names or
            len(meta['recordings'])!=len(names) or digest(folder/'scan.npz')!=meta['scan_sha256'] or
            meta['model_sha256']!=digest(robot.MODEL)):
            raise ValueError('Incomplete or wrong panel')
        for ext,extra in [('npz','scan'),('json','manifest')]:
            if {p.stem for p in folder.glob('*.'+ext)}!=names|{extra}:
                raise ValueError('Unexpected file roster')
        for file in sorted(folder.iterdir()):
            if file.suffix in ('.json','.npz'):
                files[file.relative_to(root).as_posix()] = digest(file)
        rows.extend(audit_case(folder,k,i) for k,i in enumerate(roster))
    totals = {m:sum(r[m]['success'] for r in rows) for m in OFFSETS}
    n = sum(r['eligible'] for r in rows)
    report = dict(rows=rows,files=files,triples=len(rows),eligible=n,successes=totals,
                  rescued=sum(r['eligible'] and not r['center']['success'] and
                              (r['short']['success'] or r['brake']['success']) for r in rows))
    path = root/'audit.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,report)
    else:
        compare(report,read(path),'Second-push replay')
    print('Eligible triples',n,'successes',totals,'center failures with a passing trim',report['rescued'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
