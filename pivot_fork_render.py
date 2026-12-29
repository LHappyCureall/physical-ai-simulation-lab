"""V133. Replay the Low 016 intervention with three synchronized camera tracks."""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
import traceback

import numpy as np

from budget_render import render
from continual_render import FPS,HZ,digest
from pivot_lab.branches import robot,source,audit_case
from pose_lab.audit import read

TRACKS = {'right':'right','full':'center','left':'left'}


def sample_ticks(row):
    """Slow down the shared third contact by a factor of four."""
    return sorted(set(range(0,240,8))|set(range(240,396,2))|
                  set(range(396,row['end'],8))|{row['end']})


def select(root):
    split,index = 'low',16
    folder = root/split
    k = read(folder/'manifest.json')['sources'].index(index)
    entry = audit_case(folder,k,index)
    if not entry['eligible'] or entry not in read(root/'audit.json')['rows']:
        raise ValueError('Missing physical branch')
    z,_,_ = source(split,index)
    start = z['state'][0,1:,:2].astype(float)
    prefix = entry['prefix_peak_mm']
    setup,goal,_ = robot.protocol('paired')[2](split)[index]
    rows = {}
    meta = dict(split=split,case=index,version='V133',audit=entry,sources={},
                offsets_m=[p.tolist() for p in robot.arm_layout(split)])
    for key,name in TRACKS.items():
        stem = folder/f'{name}-{k:03d}'
        for ext in ('.json','.npz'):
            file = stem.with_suffix(ext)
            meta['sources'][file.name] = digest(file)
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as a:
            row = {f:a[f] for f in ('state','tcp','q','ticks','actions','phase')}
        xy = row['state'][:,:,:2].astype(float)
        miss = np.linalg.norm(xy[:,0]-goal,axis=1)*1000.
        drift = np.linalg.norm(xy[:,1:]-start,axis=2).max(1)*1000.
        peak = np.maximum(prefix,np.maximum.accumulate(drift))
        np.testing.assert_allclose([miss[-1],peak[-1]],
            [entry[name]['miss_mm'],entry[name]['peak_mm']],atol=1.e-6,rtol=0.)
        if len(miss)<397 or row['phase'][252]!=2:
            raise ValueError('Unexpected third push timing')
        rows[key] = dict(row,end=len(miss)-1,initial=setup,goal=goal,miss=miss,peak=peak)
    return rows,meta


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    rows,meta = select(args.root)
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
        render(out,rows,meta,study=robot,sample_ticks=sample_ticks)
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)
    return status


if __name__=='__main__':
    sys.exit(main())
