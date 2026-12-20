"""Rebuild one measured V56/V46 comparison using original states and no physics rollout."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

from continual_render import FPS,HZ,MODES,camera_digest,digest,load_pair,samples,save


def select(root,direction,split=None,case=None):
    """Check a specified outcome or find the earliest pair with an executed command change."""
    from terminal_lab.robot import BLOCKS,protocol
    if direction not in ('gain','loss') or (split is None)!=(case is None):
        raise ValueError('Use gain or loss and supply both case and split, or neither')
    count = BLOCKS['paired'][1]
    if case is not None and (not 0<=case<count or split not in ('low','high')):
        raise ValueError('Invalid paired case')
    named = case is not None
    queue = [(case,split)] if named else [(i,s) for i in range(count) for s in ('low','high')]
    for inspected,(i,s) in enumerate(queue,1):
        rows,meta = load_pair(root,s,i)
        if meta['full']['success']!=(direction=='gain') or meta['v46']['success']!=(direction=='loss'):
            continue
        if not named and not meta['changes']:
            continue
        paths = [root/'paired'/s/f'{m}-{i:03d}.{suffix}' for m in MODES for suffix in ('json','npz')]
        initial,goal,props = protocol('paired')[2](s)[i]
        np.testing.assert_allclose(rows['full']['initial'],initial,rtol=0.,atol=1.e-7)
        np.testing.assert_allclose(rows['full']['goal'],goal,rtol=0.,atol=1.e-7)
        np.testing.assert_allclose(rows['full']['log']['properties']['masses_kg'],props[:,0],rtol=0.,atol=1.e-7)
        np.testing.assert_allclose(rows['full']['log']['properties']['friction'],props[:,1],rtol=0.,atol=1.e-7)
        rule = ('Named paired example checked against measured outcomes' if named else
                'First matching paired result with a changed V56 command, increasing ID then low before high')
        meta.update(direction=direction,named=named,rule=rule,inspected=inspected,hz=HZ,fps=FPS,
                    sources={p.relative_to(root).as_posix():digest(p) for p in paths})
        for m,r in rows.items():
            t = np.flatnonzero(r['peak']>20.)
            meta[m]['first_breach'] = int(t[0]) if len(t) else None
            meta[m]['stages'] = []
            for k,action in enumerate(r['actions']):
                h = r['log']['plans'][k].get('horizon',{})
                if k:
                    f = h['finalists'][h['selected']]
                    np.testing.assert_allclose(f['commands'][0],action,atol=1.e-7,rtol=0.)
                meta[m]['stages'].append(dict(push=k+1,tick=int(r['ticks'][k]),
                    body=h.get('body',0),route=h.get('route','probe'),
                    predecessors=h.get('predecessors'),expanded=h.get('expanded_parents'),
                    miss_after_mm=float(r['miss'][r['ticks'][k+1]]),
                    peak_after_mm=float(r['peak'][r['ticks'][k+1]])))
        return rows,meta
    raise ValueError('No pair passed the outcome rule')


def render(out,rows,meta):
    # No world.step(), controller, inference, or episode reset after scene creation.
    from omni.physx import get_physx_interface
    from PIL import Image
    from pxr import Gf
    from object_lab.arm import PropertyBench
    from terminal_lab.robot import protocol,arm_layout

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
                print(f'[V56 replay] {m} {j+1}/{len(ticks)} | tick {t} | max TCP error {worst:.6f} mm',
                      flush=True)
        capture[m] = dict(ticks=ticks, max_tcp_error_mm=worst, sha256=camera_digest(folder,ticks))
    version = (Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip()
    save(out/'capture.json',dict(selection=meta, isaac=version, physics_steps=0, capture=capture))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--direction',choices=('gain','loss'),required=True)
    cli.add_argument('--case',type=int,help='Explicit case ID, requires --split')
    cli.add_argument('--split',choices=('low','high'))
    target = cli.add_mutually_exclusive_group(required=True)
    target.add_argument('--select',action='store_true')
    target.add_argument('--out',type=Path)
    args = cli.parse_args()
    rows,meta = select(args.root,args.direction,args.split,args.case)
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
