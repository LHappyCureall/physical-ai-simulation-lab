"""Matched-prefix Franka execution with a gated auxiliary RGB-D stream."""
from copy import deepcopy
from functools import partial
from time import perf_counter
import hashlib
import json
import os
from pathlib import Path
import numpy as np

from descent_lab.arm import (PropertyBench, digest, FPS, PHASE, PARK, _save, FLOOR, HEIGHT,
                             joint_names, HZ, K, T, references, ServoTrace, estimate, Withdrawn)
from descent_lab.checkpoint import restore
from descent_lab import sweep
from refine_lab import servo
from pose_lab.planner import tool
from . import view,planner,robot
from .robot import BUDGET,PRIOR,EVENT,UNIFORM


class Active(ServoTrace):
    def __init__(self,bench,record,mode):
        super().__init__(bench,record)
        for field in ('ticks','rgb','depth','pose','ms'):
            self.frames['pre_'+field] = []
        for field in ('ticks','rgb','depth'):
            self.frames['aux_'+field] = []
        self.check = None
        self.mode = mode
        self.previous = dict(pre=None,servo=None)

    def image(self,rgb,depth,phase):
        f = self.frames
        top = estimate(rgb,depth,K,T,self.bench.inferred,tabletop=True)
        tick = len(f['phase'])
        if not view.request(self.mode,phase,top,tick,self.previous[phase]):
            return top
        other = view.side(self.bench)
        candidate = estimate(*other,view.K2,view.T2,self.bench.inferred,tabletop=True)
        result = view.fuse(top,candidate,f['observed'][-1],phase)
        self.previous[phase] = tick
        if phase=='servo':
            other = view.foreground(*other)
        for key,v in zip(('ticks','rgb','depth'),(tick,*other)):
            f['aux_'+key].append(v)
        return result

    def finish(self):
        for key in ('pre_ticks','aux_ticks'):
            self.frames[key] = np.asarray(self.frames[key],np.int32)
        self.frames.update(aux_K=view.K2,aux_T=view.T2)

    def glide(self,target,duration,phase):
        if phase!='descend' or self.check is None:
            return super().glide(target,duration,phase)
        # Preserve the original smoothstep and clock unless a real check fires.
        origin = self.bench.tcp()
        for k,t in enumerate(np.linspace(0.,1.,round(HZ*duration)+1)[1:],1):
            self.step(origin+(target-origin)*t*t*(3-2*t),phase)
            if k!=sweep.CHECK:
                continue
            rgb,depth = self.bench.pixels()
            clock = perf_counter()
            pose = self.image(rgb,depth,'pre')
            ms = 1000.*(perf_counter()-clock)
            f = self.frames
            tick = len(f['phase'])
            for key,v in zip(('ticks','rgb','depth','pose','ms'),(tick,rgb,depth,pose,ms)):
                f['pre_'+key].append(v)
            if self.check(pose,tick,f['q'][tick]):
                # Exit at the current XY. No lateral movement toward a new object while low.
                self.glide(np.r_[self.bench.tcp()[:2],PARK[2]],.20,'approach')
                self.glide(PARK,.55,'approach')
                f['actions'].pop()
                raise Withdrawn()
        for _ in range(24):
            self.step(target,phase)


    def controlled(self, cmd, state, origin, goal, predicted, *, policy):
        f = self.frames
        f['actions'].append(cmd.copy())
        self.glide(np.r_[cmd[:2], PARK[2]], .55, 'approach')
        self.glide(np.r_[cmd[:2], FLOOR+HEIGHT/2], .30, 'descend')
        current = desired = np.zeros(2)
        scheduled = policy.schedule(cmd)
        end = int(HZ*cmd[4])
        for k in range(1, round(HZ*(cmd[4]+.16))+1):
            if k-1 in scheduled:
                rgb, depth = self.bench.pixels()
                begin = perf_counter()
                pose = self.image(rgb,depth,'servo')
                desired = policy.feedback(pose, state, origin, goal, cmd, predicted, k-1, desired)
                elapsed = (perf_counter()-begin)*1000.
                rgb,depth = view.foreground(rgb,depth)
                for key, value in zip(('ticks','rgb','depth','pose','delta','ms'),
                                      (len(f['phase']), rgb, depth, pose, desired, elapsed)):
                    f['servo_'+key].append(value)
            current = servo.ramp(current, desired, end-k+1)
            target = tool(cmd, k/HZ)
            target[:2] += current
            self.step(target, 'push' if k <= end else 'lift')
        self.glide(PARK, .7, 'park')
        for _ in range(round(.2*HZ)):
            self.step(PARK, 'settle')



def prefix(bench,initial,goal,props,models,record):
    """Run a single shared physical probe, then park and acquire a synchronized burst."""
    bench.configure(initial,goal,props)
    trace = Active(bench,record,'v128')
    x = trace.measure()
    p = planner.plan(x,goal,5,models,bench.inferred,'v128',[])
    trace.stroke(p['commands'][0])
    trace.measure()
    burst = [bench.pixels() for _ in range(2)]
    supplement = [estimate(c,d,K,T,bench.inferred,tabletop=True) for c,d in burst]
    burst = [view.foreground(c,d) for c,d in burst]
    f = trace.frames
    f['burst_rgb'],f['burst_depth'] = map(list,zip(*burst))
    return (f,view.consensus([f['observed'][1],*supplement]),bench.q.copy(),
            bench.arm.get_dof_positions().copy(),bench.arm.get_dof_velocities().copy(),bench.cmd.copy())


def episode(bench,out,split,case,mode,initial,goal,props,models,*,plan,probe):
    name = f'{mode}-{case:03d}'
    f,consensus,q,joints,velocities,targets = probe
    measured = bench.configure(initial,goal,props)
    restore(bench,f['state'][-1])
    bench.q = q.copy()
    bench.cmd[:] = targets
    bench.arm.set_dof_positions(joints.copy(),bench.idx)
    bench.arm.set_dof_velocities(velocities.copy(),bench.idx)
    bench.arm.set_dof_position_targets(bench.cmd,bench.idx)
    trace = Active(bench,False,mode)
    trace.record = bench.side is not None and mode=='full' and case==0
    restored = trace.frames['state'][0]
    np.testing.assert_allclose(restored,f['state'][-1],atol=1.e-5,rtol=0.)
    # Transfer the measured history. All decision and camera feedback after this point is live.
    trace.frames = deepcopy(f)
    if not trace.record:
        trace.frames['studio_ticks'] = []
    trace.frames['restored'] = restored
    if mode not in ('v128','v46','nosync'):
        trace.frames['observed'][1] = consensus.copy()
    first,observed = trace.frames['observed']
    prior = plan(first.copy(),goal.copy(),BUDGET,models,bench.inferred,mode,[])
    cmd = trace.frames['actions'][0]
    np.testing.assert_array_equal(prior['commands'][0],cmd)
    history = [(first.copy(),cmd.copy(),observed.copy(),float(np.sum(f['paddle'],dtype=float)))]
    logs,planner_ticks,status = [prior],[0],'budget'
    for k in range(1,BUDGET):
        if not np.isfinite(observed).all():
            status = 'lost pose'
            break
        args = (observed.copy(),goal.copy(),BUDGET-k,models,bench.inferred,mode,list(history))
        decision = plan(*args)
        logs.append(decision)
        start = trace.frames['ticks'][-1]
        planner_ticks.append(start)

        def inspect(pose,tick,q):
            clock = perf_counter()
            withdraw = planner.preflight(decision,pose,tick,*args,tcp=planner.encoder(q))
            decision['planning_ms'] += 1000.*(perf_counter()-clock)
            return withdraw

        trace.check = inspect if 'descent128' in decision else None
        while decision['commands']:
            cmd = np.asarray(decision['commands'][0],dtype=float)
            policy = planner.select_servo(mode,k,decision)
            try:
                if policy is not None:
                    trace.controlled(cmd,observed,history[0][0],goal,np.asarray(decision['predicted'][0]),
                                     policy=policy)
                else:
                    trace.stroke(cmd)
                break
            except Withdrawn:
                continue
        else:
            status = 'planner stop'
            break
        after = trace.measure()
        impulse = float(np.sum(trace.frames['paddle'][start:],dtype=np.float64))
        history.append((observed.copy(),cmd.copy(),after.copy(),impulse))
        observed = after
    trace.finish()
    z = trace.save(out/f'{name}.npz',initial,goal)
    result = dict(split=split,mode=mode,case=case,status=status,planner_ticks=planner_ticks,shared_probe=True,
                  plans=logs,actions=z['actions'].tolist(),ticks=z['ticks'].tolist(),
                  hand_impulse_Ns=[row[3] for row in history],properties=measured,
                  paddle_Ns=z['paddle'].sum(0).tolist(),contact_Ns=z['contact'].sum(0).tolist())
    (out/f'{name}.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n',
                                  encoding='utf8',newline='\n')
    distance = np.linalg.norm(z['state'][-1,0,:2]-goal)
    checks = [q for p in logs for q in p.get('descent128',{}).get('checks',[])]
    print(f"[Panda] {name} {status} | {len(history)} strokes | {sum(q['retreat'] for q in checks)} retreats | "
          f"{distance*1000:.2f} mm",flush=True)
    return name


def collect(args,block,*,shapes,extra):
    label = "V132"
    modes, splits, source = robot.protocol(block)
    layouts = source(args.split)[:args.count]
    if not layouts or not set(args.modes) <= set(modes):
        raise ValueError(f'Empty or mismatched set of {label} trials')
    digests = dict(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                   prior_sha256=hashlib.sha256(PRIOR.read_bytes()).hexdigest(),
                   event_sha256=hashlib.sha256(EVENT.read_bytes()).hexdigest(),
                   uniform_sha256=hashlib.sha256(UNIFORM.read_bytes()).hexdigest(),
                   **references(PRIOR))
    start = perf_counter()
    models = planner.load_models(args.model)
    loading_ms = (perf_counter()-start)*1000
    scan = np.zeros((3, 7))
    scan[:, 0] = [.385, .52, .655]
    scan[:, 2] = FLOOR+HEIGHT/2+.0001
    scan[:, 6] = 1.
    bench = PropertyBench(args.out, args.renders, scan, shapes(args.split), layouts[0][2], args.studio)
    view.install(bench)
    scan_sha = bench.calibrate(scan)
    start = perf_counter()
    setup = planner.warmup(models, bench.inferred, gpu=False)
    warmup_ms = (perf_counter()-start)*1000
    print(f'[{label}] model load {loading_ms:.2f} ms, warmup {warmup_ms:.2f} ms, {setup}', flush=True)

    def timed_plan(*inputs):
        # All CPU candidate generation,
        # physics, value/risk inference and creation of the decision log are timed.
        begin = perf_counter()
        result = planner.plan(*inputs)
        result['planning_ms'] = (perf_counter()-begin)*1000
        return result

    recordings = []
    for i, (initial, goal, props) in enumerate(layouts):
        probe = prefix(bench,initial,goal,props,models,record=bool(args.studio and i==0))
        for mode in args.modes:
            stem = episode(bench, args.out, args.split, i, mode, initial, goal, props, models,
                           plan=timed_plan,probe=probe)
            recordings.append(stem)
    report = dict(
        isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
        split=args.split, seed=splits[args.split][0], block=block, modes=args.modes,
        recordings=recordings, **digests, scan_sha256=scan_sha, scan_frame='Separated pieces, zero yaw, upright',
        model_load_ms=loading_ms, warmup_ms=warmup_ms, setup_ms=setup,
        timing='Initial planning plus all approach decisions and FK in ms, excluding rendering, pose registration and motion',
        base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
        base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist(),
        shared_probe=True, sensor_storage='Full overhead decision and approach. Servo, burst and secondary servo RGB-D retain exact object-class pixels with zeros elsewhere.',
        servo='Global tick before next command. XY endpoint offset in m, smoothed by servo.ramp. Registration + feedback in ms excludes rendering.',
        servo_hz=15,
        hz=HZ, renders=args.renders, studio_fps=FPS if args.studio else None,
        phases=PHASE, joints=joint_names, stroke_budget=BUDGET,
        state='World XYZ, XYZW quaternion, linear XYZ m/s and angular XYZ rad/s',
        actions='Pusher XY start, XY end (world metres), duration (seconds)',
        depth='Camera-axis distance in metres, T maps camera to world',
        impulses='Magnitudes of pair and hand normal impulses (N s), t advances state t to t+1')
    report.update(extra or {})
    _save(args.out/'manifest.json', report)

def run(args):
    block = os.environ['FOCUS_BLOCK']
    checkpoint = robot.MODEL
    if (digest(args.model)!=digest(checkpoint) or args.renders!=6
            or args.split not in robot.protocol(block)[1]):
        raise ValueError('Use the correct frozen checkpoint and scene')
    collect(args,block,
            shapes=partial(robot.arm_layout,block=block),
            extra=dict(tail_sha256=digest(robot.TAIL),learn130_sha256=digest(robot.ACTOR),
                       learned_sha256=digest(robot.LEARN),sweep_sha256=digest(robot.SWEEP),
                       solver_workers=planner.WORKERS,early_sha256=digest(robot.EARLY),
                       regress_sha256=digest(robot.REGRESS),value_sha256=digest(robot.VALUE),tip_sha256=digest(robot.TIP),
                       reach_model_sha256=digest(robot.REACH),lift_sha256=digest(robot.LIFT),servo_fast_hz=30,
                       seed_sha256=digest(robot.SEED),second_sha256=digest(robot.SECOND),
                       control_sha256=digest(robot.CONTROL),basegen_sha256=digest(robot.BASEGEN),
                       frozen_sha256=digest(robot.FROZEN),world_sha256=digest(robot.WORLD),
                       policy_sha256=digest(robot.POLICY),hard_sha256=digest(robot.HARD),
                       viability_sha256=digest(robot.VIABILITY),servo_hz=15,servo_low_hz=7.5,
                       feedback='RGB-D at decision boundaries and 44 ticks into enabled descents and 7.5/15/30 Hz visual feedback including guarded lift.'))
