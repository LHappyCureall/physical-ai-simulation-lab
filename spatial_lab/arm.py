"""Joint-driven V22 arm trials with RGB-D observations and scalar hand impulses."""
import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image

from object_lab.arm import PropertyBench
from pose_lab.arm import FPS, LIMIT, PHASE, Trace, _save
from pose_lab.geometry import FLOOR, HEIGHT
from probe_push.franka_ik import joint_names
from probe_push.franka_scene import HZ
from .robot import V20_WEIGHTS, arm_layout, robot


def episode(bench, out, split, case, mode, initial, goal, props, models, *, plan=None, studio='orient',
            budget=LIMIT):
    if plan is None:
        from .planner import plan
    name = f'{mode}-{case:03d}'
    measured = bench.configure(initial, goal, props)
    trace = Trace(bench, bench.side is not None and mode == studio and case == 0)
    observed = trace.measure()
    if case == 0:
        Image.fromarray(trace.frames['rgb'][0]).save(out/f'{name}-initial.png')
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


def run(args, *, controller=None, layouts=robot, shapes=arm_layout, studio='orient',
        baseline=V20_WEIGHTS, digest_key='v20_sha256'):
    if controller is None:
        from . import planner as controller
    selected = list(layouts(args.split))[:args.count]
    if not selected:
        raise ValueError('Empty set of Panda layouts')
    model_sha = hashlib.sha256(args.model.read_bytes()).hexdigest()
    prior_sha = hashlib.sha256(baseline.read_bytes()).hexdigest()
    models = controller.load_models(args.model)
    initial_scan = np.zeros((3, 7))
    initial_scan[:, 0] = [.385, .52, .655]
    initial_scan[:, 2] = FLOOR+HEIGHT/2+.0001
    initial_scan[:, 6] = 1.
    bench = PropertyBench(args.out, args.renders, initial_scan, shapes(args.split),
                          np.asarray(selected[0][2]), args.studio)
    scan_sha = bench.calibrate(initial_scan)
    recordings = []
    for i, (initial, goal, props) in enumerate(selected):
        for mode in args.modes:
            recordings.append(episode(bench, args.out, args.split, i, mode, np.asarray(initial),
                                      np.asarray(goal), np.asarray(props), models,
                                      plan=controller.plan, studio=studio))
    report = dict(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                  split=args.split, modes=args.modes, recordings=recordings,
                  scan_sha256=scan_sha, scan_frame="Separated pieces, zero yaw, upright",
                  model_sha256=model_sha, **{digest_key: prior_sha},
                  base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
                  base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist(),
                  feedback='After each stroke, RGB-D poses and a scalar hand impulse summed over the stroke',
                  hz=HZ, renders=args.renders, studio_fps=FPS if args.studio else None,
                  phases=PHASE, joints=joint_names, stroke_budget=LIMIT,
                  state='World XYZ, XYZW quaternion, linear XYZ m/s and angular XYZ rad/s',
                  actions='Pusher XY start, XY end (world metres), duration (seconds)',
                  depth='Camera-axis distance in metres, T maps camera to world',
                  impulses='Magnitudes of pair and hand normal impulses (N s), t advances state t to t+1')
    _save(args.out/'manifest.json', report)
