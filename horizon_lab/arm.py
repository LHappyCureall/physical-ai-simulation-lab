"""Measure the deployed planner inside Isaac Sim between RGB-D bursts and joint commands."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from object_lab.arm import PropertyBench
from pose_lab.arm import FPS, PHASE, _save
from pose_lab.geometry import FLOOR, HEIGHT
from probe_push.franka_ik import joint_names
from probe_push.franka_scene import HZ
from spatial_lab.arm import episode
from .robot import arm_layout, protocol, budget, PRIOR
from reach_lab.robot import references


def run(args):
    block = os.environ["HORIZON_BLOCK"]
    from . import planner
    modes, splits, source = protocol(block)
    layouts = source(args.split)[:args.count]
    if not layouts or not set(args.modes) <= set(modes):
        raise ValueError('Empty or mismatched set of V40 trials')
    digests = dict(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                   prior_sha256=hashlib.sha256(PRIOR.read_bytes()).hexdigest(),
                   **references(PRIOR))
    start = perf_counter()
    models = planner.load_models(args.model)
    loading_ms = (perf_counter()-start)*1000
    scan = np.zeros((3, 7))
    scan[:, 0] = [.385, .52, .655]
    scan[:, 2] = FLOOR+HEIGHT/2+.0001
    scan[:, 6] = 1.
    bench = PropertyBench(args.out, args.renders, scan, arm_layout(args.split), layouts[0][2], args.studio)
    scan_sha = bench.calibrate(scan)
    start = perf_counter()
    setup = planner.warmup(models, bench.inferred, gpu=False)
    warmup_ms = (perf_counter()-start)*1000
    print(f'[V40] model load {loading_ms:.2f} ms, warmup {warmup_ms:.2f} ms, {setup}', flush=True)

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
                           plan=timed_plan, studio='reserve' if block == 'reserve' else 'full',
                           budget=budget(block))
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
        feedback='After each stroke, RGB-D poses and a scalar hand impulse summed over the stroke',
        hz=HZ, renders=args.renders, studio_fps=FPS if args.studio else None,
        phases=PHASE, joints=joint_names, stroke_budget=budget(block),
        state='World XYZ, XYZW quaternion, linear XYZ m/s and angular XYZ rad/s',
        actions='Pusher XY start, XY end (world metres), duration (seconds)',
        depth='Camera-axis distance in metres, T maps camera to world',
        impulses='Magnitudes of pair and hand normal impulses (N s), t advances state t to t+1')
    _save(args.out/'manifest.json', report)
