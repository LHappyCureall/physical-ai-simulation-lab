"""Run V49 inside Isaac Sim. Keep the V46 servo and original five-push limit."""
import os
from pathlib import Path

import numpy as np

from object_lab.arm import PropertyBench
from object_lab.observations import digest
from passage_lab import planner as baseline, servo
from pose_lab.arm import PHASE, _save
from pose_lab.geometry import FLOOR, HEIGHT
from probe_push.franka_ik import joint_names
from refine_lab.arm import episode
from spatial_lab.robot import arm_layout
from . import planner,robot


def run(args):
    passive = tuple(args.modes) == ('passive',)
    if (args.split not in robot.SPLIT or (not passive and tuple(args.modes) != tuple(robot.PHASES))
            or args.studio or args.count is not None or args.renders != 6
            or digest(args.model) != digest(robot.MODEL)):
        raise ValueError('Select low or high and keep the frozen V46 checkpoint and complete schedule')
    meta = robot.schedule(args.split,passive=passive)
    _save(args.out/'schedule.json',meta)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = FLOOR+HEIGHT/2+.0001
    scan[:,6] = 1.
    layouts = robot.layouts('explore',args.split)
    bench = PropertyBench(args.out,args.renders,scan,arm_layout(args.split),layouts[0][2],False)
    sha = bench.calibrate(scan)
    models = baseline.load_models(args.model)
    baseline.warmup(models,bench.inferred,gpu=False)
    agent = planner.Agent(passive=passive)
    completed = []
    try:
        for phase in robot.PHASES:
            if phase == 'test':
                agent.model.freeze()
                np.savez_compressed(args.out/'weights.npz',**agent.model.snapshot())
                _save(args.out/'labels.json',agent.feedback)
                meta['freeze'] = dict(updates=agent.model.count,after=len(completed),
                                      weights=digest(args.out/'weights.npz'),
                                      labels=digest(args.out/'labels.json'))
                _save(args.out/'freeze.json',meta['freeze'])
                print(f'[V49] Locked {agent.model.count} camera updates before test',flush=True)
                if passive:
                    # Reuse the active study's held-out V46 actions for both predictors.
                    break
            for i,layout in enumerate(robot.layouts(phase,args.split)):
                agent.begin(phase,i)
                name = episode(bench,args.out,args.split,i,phase,*layout,models,plan=agent.timed,
                               budget=robot.BUDGET,select_servo=servo.select)
                with np.load(args.out/f'{name}.npz',allow_pickle=False) as z:
                    agent.finish(z['observed'][-1])
                completed.append(name)
    finally:
        models[2]['engine'].close()
    if completed != meta['recordings']:
        raise ValueError('Incorrect run order')
    meta.update(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),scan_sha256=sha,
                phases=PHASE,joints=joint_names,
                base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
                base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist(),
                feedback='RGB-D plus summed hand impulse between pushes. V46 servo in both phases.',
                state='Body XYZ in m, XYZW quaternion, linear XYZ in m/s, angular XYZ in rad/s',
                actions='Start XY, end XY in m and push duration in seconds',
                depth='Camera-axis depth in m. T maps the camera to world coordinates.',
                impulses='Normal impulse magnitudes in N s from state t to t+1')
    _save(args.out/'manifest.json',meta)
