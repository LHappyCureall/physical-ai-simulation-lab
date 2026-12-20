"""Physical fork replay using the same RGB-D servo and Franka setup as V46."""
import os
from pathlib import Path

import numpy as np

from object_lab.arm import PropertyBench
from passage_lab import robot as v46, servo
from pose_lab.arm import PHASE, _save
from pose_lab.geometry import FLOOR, HEIGHT
from probe_push.franka_ik import joint_names
from refine_lab.arm import episode
from . import fork


def run(args):
    if (args.split not in fork.SPLITS or tuple(args.modes) != fork.MODES or args.count is not None
            or args.studio or args.renders != 6):
        raise ValueError('Use --split low or high and leave the complete fork design unchanged')
    specs = fork.select(args.split,args.model)
    meta = fork.manifest(args.split,specs)
    _save(args.out/'schedule.json',meta)
    layouts = v46.protocol('paired')[2](args.split)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = FLOOR+HEIGHT/2+.0001
    scan[:,6] = 1.
    bench = PropertyBench(args.out,args.renders,scan,v46.arm_layout(args.split),layouts[0][2],False)
    sha = bench.calibrate(scan)
    completed = []
    for spec in specs:
        case = spec['case']
        for mode in spec['order']:
            commands = fork.script(spec,mode)
            print(f"[Fork] {args.split} {case:03d} push {spec['push']} {mode}",flush=True)
            name = episode(bench,args.out,args.split,case,mode,*layouts[case],commands,
                           plan=fork.replay,budget=spec['push'],select_servo=servo.select)
            completed.append(name)
    if completed != meta['recordings']:
        raise ValueError('Unexpected acquisition sequence')
    meta.update(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                scan_sha256=sha,phases=PHASE,joints=joint_names,
                base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
                base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist(),
                control='Replayed commands and forecasts. Fresh RGB-D with V46 in-stroke feedback.',
                state='World XYZ, XYZW, linear XYZ m/s and angular XYZ rad/s',
                actions='Paddle XY start and end in world metres, duration in seconds',
                depth='Camera-axis depth in metres, T maps camera to world',
                impulses='Magnitude in N s for the interval between states t and t+1',
                servo='Tick before next command, XY offset in metres with the V42 ramp',
                stop='Budget equals intervention push number, no subsequent planning.')
    _save(args.out/'manifest.json',meta)
