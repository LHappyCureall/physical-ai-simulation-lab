"""Measure the deployed planner inside Isaac Sim between RGB-D bursts and joint commands."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from object_lab.arm import PropertyBench
from pose_lab.arm import FPS, PHASE, PARK, Trace, _save
from pose_lab.geometry import FLOOR, HEIGHT
from probe_push.franka_ik import joint_names
from probe_push.franka_scene import HZ, K, T
from reach_lab.robot import references
from pose_lab.planner import tool
from unified_lab.vision import estimate
from . import servo
from .robot import arm_layout, protocol, BUDGET, PRIOR, UNIFORM, EVENT


class ServoTrace(Trace):
    """Capture full RGB-D inputs and the correction actually sent to the servo."""
    def __init__(self, bench, record):
        super().__init__(bench, record)
        for key in ('ticks', 'rgb', 'depth', 'pose', 'delta', 'ms'):
            self.frames['servo_'+key] = []

    def controlled(self, cmd, state, origin, goal, predicted, *, policy=servo):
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
                pose = estimate(rgb, depth, K, T, self.bench.inferred, tabletop=True)
                desired = policy.feedback(pose, state, origin, goal, cmd, predicted, k-1, desired)
                elapsed = (perf_counter()-begin)*1000.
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


def episode(bench, out, split, case, mode, initial, goal, props, models, *, plan=None, studio='full',
            budget=BUDGET, select_servo=None):
    if plan is None:
        from .planner import plan
    name = f'{mode}-{case:03d}'
    measured = bench.configure(initial, goal, props)
    trace = ServoTrace(bench, bench.side is not None and mode == studio and case == 0)
    observed = trace.measure()
    logs, planner_ticks, history, status = [], [], [], 'budget'
    for k in range(budget):
        if not np.isfinite(observed).all():
            status = 'lost pose'
            break
        decision = plan(observed.copy(), goal.copy(), budget-k, models, bench.inferred, mode, list(history))
        logs.append(decision)
        start = trace.frames['ticks'][-1]
        planner_ticks.append(start)
        if not decision['commands']:
            status = 'planner stop'
            break
        cmd = np.asarray(decision['commands'][0], dtype=float)
        policy = (select_servo(mode, k, decision) if select_servo is not None else
                  servo if servo.enabled(mode, k, decision) else None)
        if policy is not None:
            trace.controlled(cmd, observed, history[0][0], goal, np.array(decision['predicted'][0]),
                             policy=policy)
        else:
            trace.stroke(cmd)
        after = trace.measure()
        # A single scalar per stroke is exposed. Neither contact labels nor simulator states
        # are supplied to the planner.
        impulse = float(np.sum(trace.frames['paddle'][start:], dtype=np.float64))
        history.append((observed.copy(), cmd.copy(), after.copy(), impulse))
        observed = after
    z = trace.save(out/f'{name}.npz', initial, goal)
    result = dict(split=split, mode=mode, case=case, status=status, planner_ticks=planner_ticks,
                  plans=logs, actions=z['actions'].tolist(), ticks=z['ticks'].tolist(),
                  hand_impulse_Ns=[row[3] for row in history], properties=measured,
                  paddle_Ns=z['paddle'].sum(0).tolist(), contact_Ns=z['contact'].sum(0).tolist())
    _save(out/f'{name}.json', result)
    distance = np.linalg.norm(z['state'][-1, 0, :2]-goal)
    print(f"[Panda] {name} {status} | {len(z['actions'])} strokes | "
          f"{z['paddle'].sum():.4f} Ns | {distance*1000:.2f} mm", flush=True)
    return name


def run(args):
    block = os.environ["REFINE_BLOCK"]
    from . import planner
    collect(args, block, planner, protocol)


def collect(args, block, planner, protocol, *, label='V42', select_servo=None, extra=None,
            shapes=arm_layout):
    modes, splits, source = protocol(block)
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
                           plan=timed_plan, studio='full',
                           budget=BUDGET, select_servo=select_servo)
            # Preserve all candidates and their full numerical precision without JSON indentation.
            path = args.out/f'{stem}.json'
            raw = json.loads(path.read_text(encoding='utf8'))
            path.write_text(json.dumps(raw, separators=(',', ':'), allow_nan=False)+'\n',
                            encoding='utf8', newline='\n')
            recordings.append(stem)
    report = dict(
        isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
        split=args.split, seed=splits[args.split][0], block=block, modes=args.modes,
        recordings=recordings, **digests, scan_sha256=scan_sha, scan_frame='Separated pieces, zero yaw, upright',
        model_load_ms=loading_ms, warmup_ms=warmup_ms, setup_ms=setup,
        timing='Planner wall time per decision in ms, including synchronization, excluding sensing and control',
        base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
        base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist(),
        feedback='RGB-D + hand impulse after strokes, 15 Hz RGB-D during selected target pushes',
        servo='Global tick before next command. XY endpoint offset in m, smoothed by servo.ramp. Registration + feedback in ms excludes rendering.',
        servo_hz=HZ//servo.PERIOD,
        hz=HZ, renders=args.renders, studio_fps=FPS if args.studio else None,
        phases=PHASE, joints=joint_names, stroke_budget=BUDGET,
        state='World XYZ, XYZW quaternion, linear XYZ m/s and angular XYZ rad/s',
        actions='Pusher XY start, XY end (world metres), duration (seconds)',
        depth='Camera-axis distance in metres, T maps camera to world',
        impulses='Magnitudes of pair and hand normal impulses (N s), t advances state t to t+1')
    report.update(extra or {})
    _save(args.out/'manifest.json', report)
