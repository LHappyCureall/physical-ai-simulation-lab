"""Calibrate one V55 shape set and continue the same surface's visual learner."""
import os
from pathlib import Path

import numpy as np

from object_lab.arm import PropertyBench
from object_lab.observations import digest
from passage_lab import planner as baseline,servo
from pose_lab.arm import PHASE,_save
from pose_lab.geometry import FLOOR,HEIGHT
from probe_push.franka_ik import joint_names
from refine_lab.arm import episode
from . import explore,robot


def run(args):
    block = os.environ['TERMINAL_EXPLORATION']
    split,out = args.split,args.out
    meta = explore.schedule(block,split)
    mode = meta['mode']
    if (args.count is not None or args.studio or args.renders!=6 or tuple(args.modes)!=(mode,)
            or digest(args.model)!=digest(explore.MODEL) or out.name!=split or out.parent.name!=block):
        raise ValueError('Keep the V46 policy, fixed schedule and root/block/split structure')
    agent,parent = explore.resume(out.parents[1],block,split)
    meta.update(parent=parent,updates_before=agent.model.count)
    _save(out/'schedule.json',meta)
    layouts = robot.protocol(block)[2](split)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = FLOOR+HEIGHT/2+.0001
    scan[:,6] = 1.
    bench = PropertyBench(out,6,scan,robot.arm_layout(split,block=block),layouts[0][2],False)
    sha = bench.calibrate(scan)
    models = baseline.load_models(args.model)
    baseline.warmup(models,bench.inferred,gpu=False)
    names = []
    print(f'[V55] {block} {split} | {agent.model.count} earlier updates | frozen={agent.model.frozen}',flush=True)
    try:
        for i,layout in enumerate(layouts):
            agent.begin(mode,i)
            name = episode(bench,out,split,i,mode,*layout,models,plan=agent.timed,
                           budget=explore.BUDGET,select_servo=servo.select)
            with np.load(out/f'{name}.npz',allow_pickle=False) as z:
                agent.finish(z['observed'][-1])
            names.append(name)
    finally:
        models[2]['engine'].close()
    if names!=meta['recordings'] or (mode=='test' and agent.feedback):
        raise RuntimeError('Protocol violation')
    agent.model.freeze()
    np.savez_compressed(out/'weights.npz',**agent.model.snapshot())
    _save(out/'labels.json',agent.feedback)
    data = {f'{stem}.{s}':digest(out/f'{stem}.{s}') for stem in names for s in ('npz','json')}
    meta.update(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),scan_sha256=sha,
                sources=data,updates_after=agent.model.count,weights=digest(out/'weights.npz'),
                labels=digest(out/'labels.json'),phases=PHASE,joints=joint_names,
                base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
                base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist(),
                feedback='V46 visual servo, target forecast correction from prior RGB-D observations',
                state='World XYZ in m, XYZW quaternion, linear XYZ in m/s, angular XYZ in rad/s',
                actions='Start XY, end XY in m and push duration in seconds',
                depth='Camera-axis depth in m. T maps the camera to world coordinates.',
                impulses='Normal impulse magnitudes in N s from state t to t+1')
    _save(out/'manifest.json',meta)
