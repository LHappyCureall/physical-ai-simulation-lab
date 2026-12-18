"""Capture an RGB-D Panda stroke into a fork of four spheres. Run with Isaac Sim."""
import argparse
import os
from pathlib import Path
import sys
import traceback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path, help='New capture directory')
    p.add_argument('--renders', type=int, choices=range(2, 9), default=4)
    p.add_argument('--tail', type=int, default=180, help='Frames after the final hand impulse at 30 Hz')
    p.add_argument('--studio', action='store_true', help='Record synchronized oblique JPEG views')
    a = p.parse_args()
    if a.tail < 1:
        p.error('Expected a positive number of frames')
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.argv = sys.argv[:1]
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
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
        from graph_lab.franka import launch
        launch(out, a.renders, a.tail, a.studio)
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
