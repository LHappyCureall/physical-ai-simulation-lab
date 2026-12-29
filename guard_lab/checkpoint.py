"""New physical suffixes from the measured V120 post-probe or post-second-push object state.

This resets object transforms and velocities once, with Franka in park. It does
not attempt to restore solver contact caches or previously sampled RGB-D.
"""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import branches,robot
from finale_lab import tip
from finale_lab.branch_audit import gaps

POSITION_MM = 2.
ROTATION_DEG = 5.


def stitch(log,z,original_log,original_z):
    """Return a virtual prefix plus recorded suffix for discounted return accounting."""
    n = len(z['actions'])
    prefix = log['prefix']
    if prefix not in (1,2) or not 1<=n<=5-prefix or len(z['ticks'])!=n+1 or z['ticks'][0]!=0 or z['ticks'][-1]!=len(z['state'])-1:
        raise ValueError('Malformed suffix')
    if not np.array_equal(z['goal'],original_z['goal']):
        raise ValueError('Wrong goal')
    k = int(original_z['ticks'][prefix])
    join = dict(log,plans=original_log['plans'][:prefix]+log['plans'],
                actions=original_log['actions'][:prefix]+log['actions'])
    data = dict(goal=z['goal'],ticks=np.r_[original_z['ticks'][:prefix],k+z['ticks']],
                state=np.concatenate((original_z['state'][:k],z['state'])),
                actions=np.concatenate((original_z['actions'][:prefix],z['actions'])),
                observed=np.concatenate((original_z['observed'][:prefix],z['observed'])))
    join['ticks'] = data['ticks'].tolist()
    return join,data


def restore(bench,state):
    idx = np.arange(3,dtype=np.uint32)
    values = state[bench.ids].astype(np.float32)
    bench.bodies.set_transforms(np.ascontiguousarray(values[:,:7]),idx)
    bench.bodies.set_velocities(np.ascontiguousarray(values[:,7:]),idx)


def source(split,index):
    stem = robot.v120.ROOT/'paired'/split/f'full-{index:03d}'
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        return read(stem.with_suffix('.json')),{k:z[k] for k in ('state','observed','ticks','actions','goal')}


def suffix(bench,out,split,k,index,mode,model,replay,props):
    from pose_lab.arm import _save
    from refine_lab.arm import ServoTrace
    from finale_lab import servo
    original,z = source(split,index)
    prefix = len(replay.rows[k][3])-1
    initial = z['state'][z['ticks'][prefix]]
    goal = z['goal']
    measured = bench.configure(initial[:,:7],goal,props)
    restore(bench,initial)
    trace = ServoTrace(bench,False)
    obs = trace.measure()
    if not np.isfinite(obs).all():
        raise ValueError('Cannot register the restored start')
    history = []
    # Replay estimator bookkeeping for the completed historical commands.
    for j in range(prefix):
        replay.plan(z['observed'][j],goal,5-j,model,bench.inferred,mode,list(history))
        history.append((z['observed'][j],z['actions'][j],z['observed'][j+1],original['hand_impulse_Ns'][j]))
    plans = []
    status = 'budget'
    for j in range(prefix,5):
        if not np.isfinite(obs).all():
            status = 'lost pose'
            break
        choice = replay.plan(obs.copy(),goal.copy(),5-j,model,bench.inferred,mode,list(history))
        plans.append(choice)
        if not choice['commands']:
            status = 'planner stop'
            break
        cmd = np.array(choice['commands'][0])
        start = trace.frames['ticks'][-1]
        policy = servo.select('full',j,choice)
        trace.controlled(cmd,obs,z['observed'][0],goal,np.array(choice['predicted'][0]),policy=policy)
        after = trace.measure()
        impulse = float(np.sum(trace.frames['paddle'][start:],dtype=np.float64))
        history.append((obs.copy(),cmd.copy(),after.copy(),impulse))
        obs = after
    name = f'{mode}-{k:03d}'
    raw = trace.save(out/(name+'.npz'),initial[:,:7],goal)
    result = dict(case=k,split=split,mode=mode,source=index,prefix=prefix,properties=measured,status=status,
                  plans=plans,ticks=raw['ticks'].tolist(),actions=raw['actions'].tolist(),
                  hand_impulse_Ns=[h[-1] for h in history[prefix:]])
    _save(out/(name+'.json'),result)
    print(f'[Panda] {name} from {index} {status} | {len(raw["actions"])} strokes',flush=True)
    return name


def run(args):
    import os
    from pathlib import Path
    from object_lab.arm import PropertyBench
    from pose_lab.arm import _save
    from pose_lab.geometry import FLOOR,HEIGHT
    from finale_lab import planner
    if tuple(args.modes)!=branches.MODES or args.renders!=6 or args.studio or digest(args.model)!=digest(robot.MODEL):
        raise ValueError('Expected a pair of recorded early pushes')
    split = args.split
    rows = branches.schedule(split)[:args.count]
    _,_,source_layouts = robot.v120.protocol('paired')
    layouts = source_layouts(split)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = FLOOR+HEIGHT/2+.0001
    scan[:,6] = 1.
    bench = PropertyBench(args.out,args.renders,scan,robot.v120.arm_layout(split),layouts[0][2],False)
    scan_sha = bench.calibrate(scan)
    models = planner.load_models()
    planner.warmup(models,bench.inferred,gpu=False)
    replay = branches.Replay(rows)
    recordings = []
    for k,(index,_,_,_) in enumerate(rows):
        for mode in args.modes:
            recordings.append(suffix(bench,args.out,split,k,index,mode,models,replay,layouts[index][2]))
    _save(args.out/'manifest.json',dict(block='checkpoints',split=split,modes=args.modes,
          recordings=recordings,scan_sha256=scan_sha,sources=[r[0] for r in rows],swaps=[r[1] for r in rows],
          prefixes=[len(r[3])-1 for r in rows],source_sha256=[r[2] for r in rows],hz=240,renders=args.renders,model_sha256=digest(robot.MODEL),
          isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
          reset='Stored pre-contact object poses and velocities, fresh parked Franka, fresh RGB-D. Suffix only.'))


def audit_case(folder,k,entry):
    i,j,_,prefix = entry
    split = folder.name
    original,data = source(split,i)
    t = len(prefix)-1
    states = [data['state'][data['ticks'][t]].astype(float)]
    results = {}
    for side in branches.MODES:
        stem = folder/f'{side}-{k:03d}'
        log = read(stem.with_suffix('.json'))
        if log['prefix']!=t or (log['split'],log['case'],log['source'],log['mode'])!=(split,k,i,side):
            raise ValueError('Wrong checkpoint')
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
            joined,q = stitch(log,z,original,data)
            states.append(z['state'][0].astype(float))
        h = prefix[t]['horizon']
        pick = j if side=='swap' else h['selected']
        choice = h['finalists'][pick]
        if (not choice['feasible'] or pick!=joined['plans'][t]['horizon']['selected']
                or not np.isfinite(q['state']).all() or not np.allclose(q['actions'][t],choice['commands'][0],rtol=0.,atol=1.e-8)
                or not np.allclose(q['actions'],joined['actions'],rtol=0.,atol=1.e-8)):
            raise ValueError('Unverified fork')
        peers = q['state'][:,1:,:2].astype(float)
        peak = float(1000*np.linalg.norm(peers-peers[0],axis=-1).max())
        miss = float(1000*np.linalg.norm(q['state'][-1,0,:2].astype(float)-q['goal']))
        results[side] = dict(selected=pick,strokes=len(q['actions']),miss_mm=miss,peak_mm=peak,
                            tilt_deg=float(tip.inclination(q['state'][:,:,3:7].astype(float)).max()),
                            success=miss<=10. and peak<=20.,status=log['status'])
    mm,deg = gaps(states)
    velocity = float(np.max(np.abs(np.array(states)[:,:,7:]-states[0][:,7:])))
    if velocity>1.e-5 or mm>.01 or deg>.01:
        raise ValueError(f'Object checkpoint mismatch {mm} {deg} {velocity}')
    return dict(split=split,case=k,source=i,prefix=t,push=t+1,translation_mm=mm,rotation_deg=deg,velocity_max=velocity,
                eligible=mm<=POSITION_MM and deg<=ROTATION_DEG,**results)


def audit(root=robot.ROOT/'checkpoints',publish=False):
    rows,files = [],{}
    for split in robot.FAMILIES:
        folder = root/split
        roster = branches.schedule(split)
        meta = read(folder/'manifest.json')
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or meta['prefixes']!=[len(r[3])-1 for r in roster]
                or meta['sources']!=[r[0] for r in roster] or meta['swaps']!=[r[1] for r in roster]
                or meta['source_sha256']!=[r[2] for r in roster]
                or meta['recordings']!=[f'{m}-{k:03d}' for k in range(len(roster)) for m in branches.MODES]):
            raise ValueError('Incomplete checkpoint panel')
        for f in sorted(folder.iterdir()):
            if f.suffix in ('.npz','.json'):
                files[f.relative_to(root).as_posix()] = digest(f)
        rows.extend(audit_case(folder,k,r) for k,r in enumerate(roster))
    result = dict(translation_mm=POSITION_MM,rotation_deg=ROTATION_DEG,rows=rows,files=files,
                  pairs=len(rows),retained=sum(r['eligible'] for r in rows))
    dest = root/'audit.json'
    if publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest,result)
    else:
        compare(result,read(dest),'Checkpoint rollouts')
    print(len(rows),'pairs',max(r['translation_mm'] for r in rows),max(r['rotation_deg'] for r in rows))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
