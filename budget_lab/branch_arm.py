"""Isaac Sim restoration followed by fresh RGB-D servo and closed-loop V56 control."""
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from omni.physx import get_physx_interface

from object_lab.arm import PropertyBench
from object_lab.observations import digest
from passage_lab import servo
from pose_lab.arm import PHASE,_save
from pose_lab.geometry import FLOOR,HEIGHT
from probe_push.franka_ik import joint_names
from refine_lab.arm import ServoTrace
from terminal_lab import planner,robot
from . import branch


def restore(b,z,k):
    t = int(z['ticks'][k])
    b.q = z['q'][t].astype(float)
    b.cmd[0,b.order] = b.q
    vel = np.zeros_like(b.cmd)
    vel[0,b.order] = (z['q'][t]-z['q'][t-1])*240.
    b.arm.set_dof_positions(b.cmd,b.idx)
    b.arm.set_dof_velocities(vel,b.idx)
    b.arm.set_dof_position_targets(b.cmd,b.idx)
    ids = np.arange(3,dtype=np.uint32)
    b.bodies.set_transforms(np.ascontiguousarray(z['state'][t,b.ids,:7]),ids)
    b.bodies.set_velocities(np.ascontiguousarray(z['state'][t,b.ids,7:]),ids)
    b.sim.update_articulations_kinematic()
    get_physx_interface().update_transformations(True,True,False,False)
    observed,rgb,depth = b.observe()
    trace = ServoTrace(b,False)
    for key in trace.frames:
        if key in ('q','tcp','state'):
            trace.frames[key] = list(z[key][:t])+trace.frames[key]
        elif key in ('actions','rgb','depth','observed','ticks'):
            trace.frames[key] = list(z[key][:k])
        elif key.startswith('servo_'):
            trace.frames[key] = list(z[key][z['servo_ticks']<t])
        elif key!='studio_ticks':
            trace.frames[key] = list(z[key][:t])
    f = trace.frames
    f['ticks'].append(t)
    f['observed'].append(observed)
    f['rgb'].append(rgb)
    f['depth'].append(depth)
    np.testing.assert_allclose(f['state'][-1][:,:3],z['state'][t,:,:3],atol=2.e-6)
    np.testing.assert_allclose(f['q'][-1],z['q'][t],atol=2.e-6)
    np.testing.assert_allclose(f['tcp'][-1],z['tcp'][t],atol=.00015)
    return trace,b.arm.get_dof_velocities()[0,b.order].tolist()


def rollout(b,args,spec,mode,z,archive,models,layout,*,branch=branch,planner=planner,label="V57"):
    i,k = spec['case'],spec['fork_index']
    start,goal,props = layout
    props = b.configure(start,goal,props)
    trace,velocity = restore(b,z,k)
    f = trace.frames
    plans = archive['plans'][:k]
    cache = models[2]
    history = branch.history(cache,z,plans,k)
    status = 'budget'
    while len(history)<5:
        j = len(history)
        pose = f['observed'][-1]
        if not np.isfinite(pose).all():
            status = 'lost pose'
            break
        begin = perf_counter()
        if j==k:
            p = branch.intervene(archive['plans'][k],mode,spec,z['observed'][k],goal)
            branch.advance(cache,p,k)
        else:
            p = planner.plan(pose,goal,5-j,models,b.inferred,'full',history)
        p['planning_ms'] = 1000.*(perf_counter()-begin)
        plans.append(p)
        if not p['commands']:
            status = 'planner stop'
            break
        cmd = np.array(p['commands'][0])
        policy = servo.select('full',j,p)
        if policy is None:
            trace.stroke(cmd)
        else:
            trace.controlled(cmd,pose,f['observed'][0],goal,np.array(p['predicted'][0]),policy=policy)
        after = trace.measure()
        impulse = float(np.sum(f['paddle'][f['ticks'][-2]:],dtype=np.float64))
        history.append((pose,cmd,after,impulse))
    if len(history)<=k:
        raise RuntimeError('Fork action not executed')
    name = f'{mode}-{i:03d}'
    state = trace.save(args.out/(name+'.npz'),start,goal)
    log = dict(split=args.split,case=i,mode=mode,fork_index=k,fork_velocity=velocity,status=status,
               planner_ticks=f['ticks'][:len(plans)],plans=plans,actions=state['actions'].tolist(),
               ticks=f['ticks'],hand_impulse_Ns=[x[3] for x in history],properties=props,
               paddle_Ns=state['paddle'].sum(0).tolist(),contact_Ns=state['contact'].sum(0).tolist())
    log['ticks'] = state['ticks'].tolist()
    log['planner_ticks'] = log['ticks'][:len(plans)]
    _save(args.out/(name+'.json'),log)
    miss = np.linalg.norm(state['state'][-1,0,:2]-goal)*1000
    print(f'[{label}] {name} fork push {k+1}, {len(history)-k} live pushes, miss {miss:.2f} mm',flush=True)
    return name


def run(args,*,branch=branch,robot=robot,planner=planner,label="V57",origin="V56"):
    s = args.split
    if (s not in branch.DESIGN or args.studio or args.renders!=6 or args.count is not None
            or tuple(args.modes)!=branch.MODES or digest(args.model)!=digest(robot.MODEL)):
        raise ValueError('Require the complete branch design and frozen source weights')
    meta = branch.schedule(s)
    _save(args.out/'schedule.json',meta)
    layouts = robot.protocol('paired')[2](s)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = FLOOR+HEIGHT/2+.0001
    scan[:,6] = 1.
    b = PropertyBench(args.out,6,scan,robot.arm_layout(s),layouts[0][2],False)
    sha = b.calibrate(scan)
    models = planner.load_models()
    planner.warmup(models,b.inferred,gpu=False)
    names = []
    try:
        for spec in meta['cases']:
            i = spec['case']
            path = branch.source(s,i)
            archive = branch.read(path.with_suffix('.json'))
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as data:
                z = dict(data)
            for mode in spec['order']:
                names.append(rollout(b,args,spec,mode,z,archive,models,layouts[i],
                                     branch=branch,planner=planner,label=label))
    finally:
        models[2]['engine'].close()
    meta.update(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                scan_sha256=sha,recordings=names,phases=PHASE,joints=joint_names,
                base_mass_kg=b.nominal_mass.ravel()[b.order_bodies].tolist(),
                base_inertia_kg_m2=b.nominal_inertia[b.order_bodies].tolist(),
                prefix=origin+' archive before fork tick. Restored sensor at fork. New physical suffix.',
                clock='240 Hz. Fork planning time covers forced selection only.')
    _save(args.out/'manifest.json',meta)
