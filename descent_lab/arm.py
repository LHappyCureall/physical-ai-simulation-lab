"""V128 Franka execution. Abort the descent before contact, then recheck the replacement."""
from functools import partial
from time import perf_counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from object_lab.arm import PropertyBench
from object_lab.observations import digest
from pose_lab.arm import FPS, PHASE, PARK, _save
from pose_lab.geometry import FLOOR, HEIGHT
from probe_push.franka_ik import joint_names
from probe_push.franka_scene import HZ, K, T
from reach_lab.robot import references
from refine_lab.arm import ServoTrace
from unified_lab.vision import estimate
from . import planner,robot,sweep
from .robot import BUDGET,PRIOR,EVENT,UNIFORM


class Withdrawn(Exception):
    """Stop this approach without adding a push to the action history."""


class Approach(ServoTrace):
    def __init__(self,bench,record):
        super().__init__(bench,record)
        for field in ('ticks','rgb','depth','pose','ms'):
            self.frames['pre_'+field] = []
        self.check = None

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
            pose = estimate(rgb,depth,K,T,self.bench.inferred,tabletop=True)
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


def episode(bench,out,split,case,mode,initial,goal,props,models,*,plan):
    name = f'{mode}-{case:03d}'
    measured = bench.configure(initial,goal,props)
    trace = Approach(bench,bench.side is not None and mode=='full' and case==0)
    observed = trace.measure()
    logs,planner_ticks,history,status = [],[],[],'budget'
    for k in range(BUDGET):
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

        trace.check = inspect if 'descent128' in decision and mode!='novision' else None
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
    trace.frames['pre_ticks'] = np.asarray(trace.frames['pre_ticks'],np.int32)
    z = trace.save(out/f'{name}.npz',initial,goal)
    result = dict(split=split,mode=mode,case=case,status=status,planner_ticks=planner_ticks,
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
    label = "V128"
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
        for mode in args.modes:
            stem = episode(bench, args.out, args.split, i, mode, initial, goal, props, models,
                           plan=timed_plan)
            recordings.append(stem)
    report = dict(
        isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
        split=args.split, seed=splits[args.split][0], block=block, modes=args.modes,
        recordings=recordings, **digests, scan_sha256=scan_sha, scan_frame='Separated pieces, zero yaw, upright',
        model_load_ms=loading_ms, warmup_ms=warmup_ms, setup_ms=setup,
        timing='Initial planning plus all approach decisions and FK in ms, excluding rendering, pose registration and motion',
        base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
        base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist(),
        feedback='RGB-D + hand impulse after strokes, 15 Hz RGB-D during selected target pushes',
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
    block = os.environ['DESCENT_BLOCK']
    checkpoint = robot.MODEL
    if (digest(args.model)!=digest(checkpoint) or args.renders!=6
            or args.split not in robot.protocol(block)[1]):
        raise ValueError('Use the correct frozen checkpoint and scene')
    collect(args,block,
            shapes=partial(robot.arm_layout,block=block),
            extra=dict(learned_sha256=digest(robot.LEARN),sweep_sha256=digest(robot.SWEEP),
                       solver_workers=planner.WORKERS,early_sha256=digest(robot.EARLY),
                       regress_sha256=digest(robot.REGRESS),value_sha256=digest(robot.VALUE),tip_sha256=digest(robot.TIP),
                       reach_model_sha256=digest(robot.REACH),lift_sha256=digest(robot.LIFT),servo_fast_hz=30,
                       seed_sha256=digest(robot.SEED),second_sha256=digest(robot.SECOND),
                       control_sha256=digest(robot.CONTROL),basegen_sha256=digest(robot.BASEGEN),
                       frozen_sha256=digest(robot.FROZEN),world_sha256=digest(robot.WORLD),
                       policy_sha256=digest(robot.POLICY),hard_sha256=digest(robot.HARD),
                       viability_sha256=digest(robot.VIABILITY),servo_hz=15,servo_low_hz=7.5,
                       feedback='RGB-D at decision boundaries and 44 ticks into enabled descents and 7.5/15/30 Hz visual feedback including guarded lift.'))
