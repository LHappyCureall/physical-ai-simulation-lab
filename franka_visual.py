"""Joint-driven Panda launch into a mixed-shape arena. Use Isaac Sim python.bat."""
import argparse
import os
from pathlib import Path
import sys
import traceback


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", required=True, type=Path, help="New directory for the launch")
parser.add_argument("--renders", type=int, choices=range(3, 9), default=5,
                    help="Render passes per paused observation")
parser.add_argument("--tail", type=int, default=132,
                    help="Number of 30 Hz frames after the last paddle contact")
parser.add_argument("--studio", action="store_true", help="Also save oblique RTX JPEG frames")
args = parser.parse_args()
if args.tail < 1:
    parser.error("--tail must be positive")
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = sys.argv[:1]
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from isaacsim import SimulationApp

app = SimulationApp(dict(headless=True, multi_gpu=False, width=512, height=288,
    renderer="RayTracedLighting", anti_aliasing=0, extra_args=[
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
        "--/app/asyncRendering=false", "--/app/hydraEngine/waitIdle=true",
        "--/app/updateOrder/checkForHydraRenderComplete=1000",
        "--/rtx/raytracing/maxBounces=1", "--/rtx/reflections/enabled=false",
        "--/rtx/ambientOcclusion/enabled=false",
    ]))
code = 1
try:
    from visual_lab.franka import launch
    launch(out, args.renders, args.tail, args.studio)
    (out / "complete.txt").write_text("OK\n")
    code = 0
except BaseException:
    (out / "failed.txt").write_text(traceback.format_exc(), encoding="utf8")
    traceback.print_exc()
finally:
    app.close(exit_code=code)
