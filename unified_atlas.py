"""Capture marker-free shape scans and synchronized RGB-D bursts from V16 trajectories."""
import argparse
import os
import re
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Directory with unmodified PhysX recordings')
    parser.add_argument('--out', required=True, type=Path, help='New output directory')
    parser.add_argument('--splits', required=True, nargs='+')
    parser.add_argument('--renders', type=int, default=6, choices=range(2, 17))
    parser.add_argument('--hz', type=int, default=1, choices=(1, 5),
                        help='Burst rate. 1 Hz stores dense crops, 5 Hz stores nonzero pixels.')
    parser.add_argument('--smoke', action='store_true', help='Only the first two update bursts')
    parser.add_argument('--scan-only', action='store_true', help='Render just the canonical pre-trial scan')
    args = parser.parse_args()
    if args.data is None and not args.scan_only:
        parser.error('--data is required for replay')
    if any(not re.fullmatch(r'[a-zA-Z0-9_-]+', item) for item in args.splits):
        parser.error('Invalid split name')
    if len(set(args.splits)) != len(args.splits):
        parser.error('Choose each split only once')
    data, out = (args.data.resolve() if args.data else None), args.out.resolve()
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
        from unified_lab.atlas import render
        render(data, out, args.splits, args.smoke, args.renders, args.scan_only, args.hz)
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
