"""Execute V22 plans with RGB-D feedback in Isaac Sim."""
import argparse
from importlib import import_module
import os
from pathlib import Path
import sys
import traceback


def main(*, modes=('v20', 'neural', 'spatial', 'orient'), studio='orient',
         runner='spatial_lab.arm', description=__doc__, model_help='Trained V21 world model NPZ',
         splits=('dev','low','high')):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--out', type=Path, required=True, help='New recording directory')
    p.add_argument('--model', type=Path, required=True, help=model_help)
    p.add_argument('--split', choices=splits, default=splits[0])
    p.add_argument('--count', type=int, help='Run only this many cases from the beginning of the split')
    p.add_argument('--modes', nargs='+', choices=modes, default=list(modes))
    p.add_argument('--renders', type=int, default=6, choices=range(3, 13))
    p.add_argument('--studio', action='store_true', help=f'Oblique view of first {studio} trial at 15 Hz')
    args = p.parse_args()
    if (args.count is not None and args.count < 1) or len(set(args.modes)) != len(args.modes):
        p.error('Use a positive count and distinct modes')
    if args.studio and studio not in args.modes:
        p.error(f'--studio requires the {studio} mode')
    args.model = args.model.resolve(strict=True)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.argv = sys.argv[:1]
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
    app = None
    status = 1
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
        import_module(runner).run(args)
        (args.out/'complete.txt').write_text('OK\n', encoding='utf8')
        status = 0
    except BaseException:
        (args.out/'failed.txt').write_text(traceback.format_exc(), encoding='utf8')
        traceback.print_exc()
    finally:
        if app is not None:
            app.close(exit_code=status)
    return status


if __name__ == '__main__':
    sys.exit(main())
