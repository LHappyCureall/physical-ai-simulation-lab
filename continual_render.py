"""Render the first qualifying V52 paired recording with no physics rollout.

Run --select in ordinary Python. The full render requires Isaac Sim and writes
only into a fresh work directory. Neither controllers nor weights are loaded.
"""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np


HZ, FPS = 240, 30
MODES = ('v46', 'full')
RULE = ('Increasing paired case number, low before high on ties. First recorded V52 '
        'joint success with a changed first command and a matched V46 failure.')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')


def load_trial(stem):
    log = json.loads(stem.with_suffix('.json').read_text(encoding='utf8'))
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as archive:
        z = {k: archive[k] for k in ('state','ticks','actions','goal','initial','hz','q','tcp','phase')}
    end = len(z['state'])-1
    if (int(z['hz']) != HZ or z['ticks'][0] != 0 or z['ticks'][-1] != end
            or z['q'].shape != (end+1,9) or z['tcp'].shape != (end+1,3)
            or z['state'].shape != (end+1,3,13) or len(z['actions'])+1 != len(z['ticks'])
            or not np.all(np.diff(z['ticks']) > 0) or end != len(z['phase'])):
        raise ValueError(f'Unexpected source clock or shape in {stem}')
    for k in ('state','q','tcp','actions','goal'):
        if not np.isfinite(z[k]).all():
            raise ValueError(f'Nonfinite {k} in {stem}')
    np.testing.assert_array_equal(log['ticks'], z['ticks'])
    np.testing.assert_allclose(log['actions'], z['actions'], rtol=0., atol=1.e-7)
    xy = z['state'][:,:,:2].astype(float)
    miss = 1000*np.linalg.norm(xy[:,0]-z['goal'], axis=1)
    drift = 1000*np.linalg.norm(xy[:,1:]-xy[:1,1:], axis=2).max(1)
    return dict(z, log=log, end=end, miss=miss, peak=np.maximum.accumulate(drift))


def changes(row):
    """Verify the first executable command changed, even if several queues share it."""
    result = []
    for i, cmd in enumerate(row['actions']):
        plan = row['log']['plans'][i]
        np.testing.assert_allclose(cmd, plan['commands'][0], rtol=0., atol=1.e-7)
        if not i:
            continue
        h = plan['horizon']
        pool = h['finalists']
        feasible = [j for j, r in enumerate(pool) if r['feasible']]
        before, after = [min(feasible, key=lambda j:pool[j][k]) for k in ('base_cost_m','cost_m')]
        u, v = (pool[k]['commands'][0] for k in (before, after))
        np.testing.assert_allclose(cmd, v, rtol=0., atol=1.e-7)
        if (h['selected'] != after or h['learning']['before'] != before
                or h['learning']['changed'] != (u != v)):
            raise ValueError('Cannot verify the selected action')
        if u != v:
            result.append(dict(push=i+1, tick=int(row['ticks'][i]), before=before, selected=after,
                               original=u, executed=v, original_body=pool[before]['body'],
                               executed_body=pool[after]['body']))
    return result


def load_pair(root, split, case):
    stems = {m:root/'paired'/split/f'{m}-{case:03d}' for m in MODES}
    if not all(stem.with_suffix('.json').is_file() for stem in stems.values()):
        raise FileNotFoundError(f'Incomplete ordered prefix at {split} {case:03d}')
    rows = {m:load_trial(p) for m,p in stems.items()}
    a,b = rows.values()
    for k in ('initial','goal'):
        np.testing.assert_array_equal(a[k], b[k])
    if a['log']['properties'] != b['log']['properties']:
        raise ValueError('Different mass, inertia or friction on the two sides')
    report = {}
    for m,r in rows.items():
        log = r['log']
        if (log['split'], log['case'], log['mode']) != (split,case,m):
            raise ValueError('Wrong comparison identity')
        miss, peak = float(r['miss'][-1]), float(r['peak'][-1])
        report[m] = dict(end_tick=r['end'], pushes=len(r['actions']), final_mm=miss, peak_mm=peak,
                         success=miss<=10. and peak<=20.)
    return rows,dict(split=split, case=case, changes=changes(b), **report)


def select(root):
    from continual_lab.robot import BLOCKS
    inspected = 0
    for case in range(BLOCKS['paired'][1]):
        for split in ('low','high'):
            rows,meta = load_pair(root,split,case)
            inspected += 1
            if meta['v46']['success'] or not meta['full']['success'] or not meta['changes']:
                continue
            paths = [root/'paired'/split/f'{m}-{case:03d}.{suffix}'
                     for m in MODES for suffix in ('json','npz')]
            meta.update(rule=RULE, inspected=inspected, hz=HZ, fps=FPS,
                        sources={p.relative_to(root).as_posix():digest(p) for p in paths})
            return rows,meta
    raise ValueError('No qualifying recording under the fixed rule')


def samples(row):
    """Take exact recorded samples at 30 Hz and always include the true endpoint."""
    return [*range(0,row['end'],HZ//FPS),row['end']]


def camera_digest(folder,ticks):
    hashes = [digest(folder/f'{t:05d}.png') for t in ticks]
    if len(set(hashes)) < 0.5*len(ticks):
        raise ValueError('Camera stream appears frozen')
    return hashlib.sha256(''.join(hashes).encode('ascii')).hexdigest()


def render(out,rows,meta):
    # No world.step(), controller, inference, or episode reset after scene creation.
    from omni.physx import get_physx_interface
    from PIL import Image
    from pxr import Gf
    from object_lab.arm import PropertyBench
    from spatial_lab.robot import arm_layout
    from continual_lab.robot import protocol

    split = meta['split']
    initial,goal,props = protocol('paired')[2](split)[meta['case']]
    np.testing.assert_allclose(rows['full']['initial'],initial,rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(rows['full']['goal'],goal,rtol=0.,atol=1.e-7)
    bench = PropertyBench(out,3,initial,arm_layout(split),props,True)
    bench.ring.Set(Gf.Vec3d(float(goal[0]),float(goal[1]),0.))
    indices = np.arange(3,dtype=np.uint32)
    physx = get_physx_interface()
    clock = bench.world.current_time_step_index
    capture = {}
    for m,row in rows.items():
        folder = out/'frames'/m
        folder.mkdir()
        ticks = samples(row)
        worst = 0.
        for j,t in enumerate(ticks):
            bench.cmd[0,bench.order] = row['q'][t]
            bench.arm.set_dof_positions(bench.cmd,bench.idx)
            poses = np.ascontiguousarray(row['state'][t,bench.ids,:7],dtype=np.float32)
            bench.bodies.set_transforms(poses,indices)
            bench.sim.update_articulations_kinematic()
            physx.update_transformations(True,True,False,False)
            for _ in range(6 if not j else bench.renders):
                bench.world.render()
            if bench.world.current_time_step_index != clock:
                raise RuntimeError('A physics tick advanced during recorded-state replay')
            np.testing.assert_allclose(bench.arm.get_dof_positions()[0,bench.order], row['q'][t],
                                       rtol=0.,atol=2.e-6)
            state = bench.bodies.get_transforms()
            np.testing.assert_allclose(state[:,:3],poses[:,:3],rtol=0.,atol=2.e-6)
            np.testing.assert_allclose(abs(np.sum(state[:,3:]*poses[:,3:],axis=1)),1.,atol=2.e-6)
            worst = max(worst,float(1000*np.linalg.norm(bench.tcp()-row['tcp'][t])))
            if worst > .10:
                raise ValueError(f'Arm replay differs by {worst:.5f} mm at {m} tick {t}')
            rgb = bench.side.get_data('rgb')[0].numpy()[:,:,:3].copy()
            if rgb.shape != (540,960,3) or rgb.std() < 8:
                raise ValueError('Unusable camera frame')
            Image.fromarray(rgb).save(folder/f'{t:05d}.png',compress_level=1)
            if j % 60 == 0:
                print(f'[V52 replay] {m} {j+1}/{len(ticks)} | tick {t} | max TCP error {worst:.6f} mm',
                      flush=True)
        capture[m] = dict(ticks=ticks, max_tcp_error_mm=worst, sha256=camera_digest(folder,ticks))
    version = (Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip()
    save(out/'capture.json',dict(selection=meta, isaac=version, physics_steps=0, capture=capture))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    target = cli.add_mutually_exclusive_group(required=True)
    target.add_argument('--select',action='store_true')
    target.add_argument('--out',type=Path)
    args = cli.parse_args()
    rows,meta = select(args.root)
    print(json.dumps(meta, indent=2, allow_nan=False), flush=True)
    if args.select:
        return 0
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    sys.argv = sys.argv[:1]
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True,multi_gpu=False,width=512,height=288,
                            renderer='RayTracedLighting',anti_aliasing=0,extra_args=[
                                '--/exts/isaacsim.physics.newton/auto_switch_on_startup=false',
                                '--/exts/isaacsim.core.simulation_manager/default_engine=physx',
                                '--/app/asyncRendering=false','--/app/hydraEngine/waitIdle=true',
                                '--/app/updateOrder/checkForHydraRenderComplete=1000']))
    status = 1
    try:
        render(out,rows,meta)
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)
    return status


if __name__ == '__main__':
    sys.exit(main())
