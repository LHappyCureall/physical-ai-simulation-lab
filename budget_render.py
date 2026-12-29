"""Rebuild one measured V60/V46 comparison using original states and no physics rollout."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

from continual_render import FPS,HZ,MODES,camera_digest,digest,load_pair,samples,save


RULE = ('First discordant V60/V46 pair in increasing case order, tied by low, high, west, east. '
        'Prefer a changed first command during push 4 or 5, then any change, then any such result.')


def select(root,direction,split=None,case=None,*,bench=None,priority=None,rule=RULE,extra_terms=()):
    """Order measured results, checking executed commands and the four new geometries."""
    if bench is None:
        from budget_lab import robot as bench
    FAMILIES,arm_layout,protocol = bench.FAMILIES,bench.arm_layout,bench.protocol
    if direction not in ('gain','loss') or (split is None)!=(case is None):
        raise ValueError('Use gain or loss and supply both case and split, or neither')
    modes,splits,layouts = protocol('paired')
    count = splits[FAMILIES[0]][1]
    if modes!=MODES or tuple(splits)!=FAMILIES or any(v[1]!=count for v in splits.values()):
        raise ValueError('Unexpected paired protocol')
    if case is not None and (not 0<=case<count or split not in FAMILIES):
        raise ValueError('Invalid paired case')
    named = case is not None
    queue = [(case,split)] if named else [(i,s) for i in range(count) for s in FAMILIES]
    candidates = []
    for i,s in queue:
        rows,report = load_pair(root,s,i)
        if report['full']['success']!=(direction=='gain') or report['v46']['success']!=(direction=='loss'):
            continue
        changes = [r['push'] for r in report['changes']]
        rank = 0 if any(n in (4,5) for n in changes) else 1 if changes else 2
        if priority is not None:
            rank = priority(root,direction,rows,report)
        candidates.append((rank,i,s))
    if not candidates:
        raise ValueError('No pair passed the outcome rule')
    rank,i,s = min(candidates,key=lambda row:row[0])  # stable within each priority
    rows,meta = load_pair(root,s,i)
    paths = [root/'paired'/s/f'{m}-{i:03d}.{suffix}' for m in MODES for suffix in ('json','npz')]
    initial,goal,props = layouts(s)[i]
    np.testing.assert_allclose(rows['full']['initial'],initial,rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(rows['full']['goal'],goal,rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(rows['full']['log']['properties']['masses_kg'],props[:,0],rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(rows['full']['log']['properties']['friction'],props[:,1],rtol=0.,atol=1.e-7)
    rule = 'Explicit matched example, checked against measured outcomes' if named else rule
    meta.update(direction=direction,named=named,rule=rule,inspected=len(queue),hz=HZ,fps=FPS,
                candidates=len(candidates),priority=rank,friction=splits[s][2],shape_ids=list(splits[s][3]),
                offsets_m=[a.tolist() for a in arm_layout(s)],
                sources={p.relative_to(root).as_posix():digest(p) for p in paths})
    for m,r in rows.items():
        t = np.flatnonzero(r['peak']>20.)
        meta[m]['first_breach'] = int(t[0]) if len(t) else None
        meta[m]['status'] = r['log']['status']
        meta[m]['reason'] = r['log']['plans'][-1].get('reason')
        with np.load(root/'paired'/s/f'{m}-{i:03d}.npz',allow_pickle=False) as archive:
            paddle = archive['paddle']
        impulse = [float(paddle[a:b].sum(dtype=np.float64)) for a,b in zip(r['ticks'],r['ticks'][1:])]
        np.testing.assert_allclose(impulse,r['log']['hand_impulse_Ns'],rtol=0.,atol=1.e-9)
        meta[m]['stages'] = []
        for k,action in enumerate(r['actions']):
            h = r['log']['plans'][k].get('horizon',{})
            if k:
                f = h['finalists'][h['selected']]
                np.testing.assert_allclose(f['commands'][0],action,atol=1.e-7,rtol=0.)
                if m=='full':
                    if h['learning']['mode']!='full' or not f['feasible']:
                        raise ValueError('Wrong arm or infeasible action')
                    # Includes model outputs, deterministic budget and underpush costs.
                    terms = ['base_cost_m','pose_cost_m','onset_cost_m','budget_cost_m',
                             'policy_cost_delta_m','underpush_cost_m',*extra_terms]
                    np.testing.assert_allclose(sum(f[key] for key in terms),f['cost_m'],rtol=0.,atol=1.e-8)
            meta[m]['stages'].append(dict(push=k+1,tick=int(r['ticks'][k]),
                body=h.get('body',0),route=h.get('route','probe'),
                hand_impulse_Ns=impulse[k],
                predecessors=h.get('predecessors'),expanded=h.get('expanded_parents'),
                miss_after_mm=float(r['miss'][r['ticks'][k+1]]),
                peak_after_mm=float(r['peak'][r['ticks'][k+1]])))
    return rows,meta


def render(out,rows,meta,*,study=None,sample_ticks=samples):
    # No world.step(), controller, inference, or episode reset after scene creation.
    from omni.physx import get_physx_interface
    from PIL import Image
    from pxr import Gf
    from object_lab.arm import PropertyBench
    if study is None:
        from budget_lab import robot as study
    protocol,arm_layout = study.protocol,study.arm_layout
    version = meta.get('version','V60')

    split = meta['split']
    initial,goal,props = protocol('paired')[2](split)[meta['case']]
    np.testing.assert_allclose(rows['full']['initial'],initial,rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(rows['full']['goal'],goal,rtol=0.,atol=1.e-7)
    geometry = arm_layout(split)
    if [a.tolist() for a in geometry]!=meta['offsets_m']:
        raise ValueError(f'Changed {version} geometry')
    bench = PropertyBench(out,3,initial,geometry,props,True)
    bench.ring.Set(Gf.Vec3d(float(goal[0]),float(goal[1]),0.))
    indices = np.arange(3,dtype=np.uint32)
    physx = get_physx_interface()
    clock = bench.world.current_time_step_index
    capture = {}
    for m,row in rows.items():
        folder = out/'frames'/m
        folder.mkdir()
        ticks = sample_ticks(row)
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
                print(f'[{version} replay] {m} {j+1}/{len(ticks)} | tick {t} | max TCP error {worst:.6f} mm',
                      flush=True)
        capture[m] = dict(ticks=ticks, max_tcp_error_mm=worst, sha256=camera_digest(folder,ticks))
    isaac = (Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip()
    save(out/'capture.json',dict(selection=meta, isaac=isaac, physics_steps=0, capture=capture))


def main(*,selector=select,bench=None,description=__doc__):
    cli = ArgumentParser(description=description)
    cli.add_argument('root',type=Path)
    cli.add_argument('--direction',choices=('gain','loss'),required=True)
    cli.add_argument('--case',type=int,help='Explicit case ID, requires --split')
    cli.add_argument('--split',choices=('low','high','west','east'))
    target = cli.add_mutually_exclusive_group(required=True)
    target.add_argument('--select',action='store_true')
    target.add_argument('--out',type=Path)
    args = cli.parse_args()
    rows,meta = selector(args.root,args.direction,args.split,args.case)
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
        render(out,rows,meta,study=bench)
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)
    return status


if __name__ == '__main__':
    sys.exit(main())
