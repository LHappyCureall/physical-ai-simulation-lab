"""Render synchronized RGB-D bursts from recorded V15 SE(3) trajectories."""
import argparse
import os
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='Directory with unmodified PhysX recordings')
    parser.add_argument('--out', required=True, type=Path, help='New output directory')
    parser.add_argument('--splits', required=True, nargs='+', choices=('val', 'test', 'tilt', 'endurance'))
    parser.add_argument('--renders', type=int, default=8, choices=range(2, 9))
    parser.add_argument('--smoke', action='store_true', help='Only the first two one-second update bursts')
    args = parser.parse_args()
    if 'endurance' in args.splits and len(args.splits) != 1:
        parser.error('Capture the 24-second split separately')
    if len(set(args.splits)) != len(args.splits):
        parser.error('Choose each split only once')
    data, out = args.data.resolve(), args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.argv = sys.argv[:1]
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    status, app = 1, None
    try:
        from isaacsim import SimulationApp
        app = SimulationApp(dict(headless=True, multi_gpu=False, width=512, height=288,
            renderer='RayTracedLighting', anti_aliasing=0, extra_args=[
                '--/exts/isaacsim.physics.newton/auto_switch_on_startup=false',
                '--/exts/isaacsim.core.simulation_manager/default_engine=physx',
                '--/app/asyncRendering=false', '--/app/hydraEngine/waitIdle=true',
                '--/app/updateOrder/checkForHydraRenderComplete=1000',
                '--/rtx/raytracing/maxBounces=1', '--/rtx/reflections/enabled=false',
                '--/rtx/ambientOcclusion/enabled=false',
            ]))
        from pose_lab.atlas import render
        render(data, out, args.splits, args.smoke, args.renders)
        (out/'complete.txt').write_text('OK\n', encoding='utf8')
        status = 0
    except BaseException:
        (out/'failed.txt').write_text(traceback.format_exc(), encoding='utf8')
        traceback.print_exc()
    finally:
        if app is not None:
            app.close(exit_code=status)
    return status


if __name__ == '__main__':
    sys.exit(main())
