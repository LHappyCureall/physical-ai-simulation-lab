"""Post-qualification fault injection. No drill outcome participates in promotion."""
from argparse import ArgumentParser
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from object_lab.observations import digest
from pose_lab.audit import read, compare
from . import routing, robot
from .freeze import snapshot

# Intentionally challenge the controller on known historical layouts.
IDS = (1, 6, 8, 22, 2, 5)
LABEL = 'V152 high / forced V156 start / excluded from evaluation'


def run(args):
    from . import arm, planner
    if (args.split != 'high' or args.count is not None or args.renders != 6
            or args.studio or digest(args.model) != digest(robot.MODEL)):
        raise ValueError('Use the complete six-case drill with frozen weights')
    compare(snapshot(), read(robot.ROOT/'freeze.json'), 'drill controller')
    layouts = robot.v152.protocol('paired')[2]('high')
    models = planner.load_models(args.model)
    scan = np.zeros((3, 7))
    scan[:, 0] = [.385, .52, .655]
    scan[:, 2] = arm.FLOOR + arm.HEIGHT/2 + .0001
    scan[:, 6] = 1.
    bench = arm.Bench(args.out, 6, scan, robot.v152.arm_layout('high'), layouts[0][2], False)
    arm.view.install(bench)
    sha = bench.calibrate(scan)
    planner.warmup(models, bench.inferred, gpu=False)

    def timed_plan(*inputs, **options):
        begin = perf_counter()
        plan = planner.plan(*inputs, **options)
        plan['planning_ms'] = (perf_counter() - begin)*1000
        return plan

    controller = routing.Router('full')
    names = []
    for i, source in enumerate(IDS):
        chosen = controller.select(i)
        print(f'[Injection] historical High {source:03d}, active {chosen}', flush=True)
        initial, goal, props = layouts[source]
        arm.rebuild(bench)
        bench.drive_tape = []
        probe = arm.prefix(bench, initial, goal, props, models, record=False)
        probe[0]['drive'] = bench.drive_tape
        bench.drive_tape = None
        name = arm.episode(bench, args.out, 'high', i, chosen, initial, goal, props,
                           models, plan=timed_plan, probe=(probe, arm.capture(bench)))
        names.append(name)
        outcome = routing.result(args.out/name)
        controller.observe(outcome['success'], outcome['breach'])
        print(controller.rows[-1], flush=True)
    arm._save(args.out/'manifest.json', dict(
        split='high', block='drill', description=LABEL, history=list(IDS),
        freeze=digest(robot.ROOT/'freeze.json'), recordings=names, route=controller.rows,
        scan_sha256=sha, hz=240, renders=6, shared_probe=True,
        isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
        base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
        base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist()))


def verify(folder):
    from .score import trial, _scan
    meta = read(folder/'manifest.json')
    if ((folder/'complete.txt').read_text().strip() != 'OK' or (folder/'failed.txt').exists()
            or meta['history'] != list(IDS) or meta['description'] != LABEL
            or meta['block'] != 'drill' or meta['split'] != 'high'
            or meta['freeze'] != digest(robot.ROOT/'freeze.json')):
        raise ValueError('Invalid injection record')
    layouts = robot.v152.protocol('paired')[2]('high')
    scan = _scan(folder/'scan.npz', meta['scan_sha256'])
    names = []
    active = 'full'
    rows = []
    for i, source in enumerate(IDS):
        names.append(f'{active}-{i:03d}')
        score = trial(folder, meta, scan, layouts[source], 'high', i, active)
        rollback = active == 'full' and (not score['success'] or score['breach'])
        following = 'v148' if rollback else active
        rows.append(dict(case=i, chosen=active, success=score['success'], breach=score['breach'],
                         rollback=rollback, next=following))
        active = following
    compare(names, meta['recordings'], 'single-controller executions')
    compare(rows, meta['route'], 'post-failure controller sequence')
    print(LABEL, rows)
    print('Fallback exercised on next trial:', any(r['rollback'] for r in rows[:-1]))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    verify(**vars(cli.parse_args()))
