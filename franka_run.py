"""Isaac Sim RTX + PhysX runner for real joint-driven contact experiments."""
import argparse
import os
from pathlib import Path
import sys
import traceback

parser = argparse.ArgumentParser()
parser.add_argument("job", choices=("smoke", "calibrate", "pilot", "test", "confirm", "demo"))
parser.add_argument("--out", required=True, type=Path)
parser.add_argument("--calibration", type=Path, help="Optional response sweep CSV for pilot, test, confirm or demo")
parser.add_argument("--renders", type=int, choices=range(3, 9), default=5,
                    help="Render passes per frozen physics observation (original test used 3)")
args = parser.parse_args()
if args.calibration:
    if args.job in ("smoke", "calibrate"):
        parser.error("Only pilot, test, confirm and demo consume a calibration file")
    args.calibration = args.calibration.resolve(strict=True)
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
        "--/app/asyncRendering=false","--/app/hydraEngine/waitIdle=true",
        "--/app/updateOrder/checkForHydraRenderComplete=1000",
        "--/rtx/raytracing/maxBounces=1", "--/rtx/reflections/enabled=false",
        "--/rtx/ambientOcclusion/enabled=false",
    ]))
code = 1
try:
    from probe_push.franka_scene import Bench
    bench = Bench(out, args.renders)
    if args.job == "smoke":
        bench.smoke()
    else:
        from probe_push.franka_trials import run
        run(bench, out, args.job, args.calibration)
    (out / "complete.txt").write_text("OK\n")
    code = 0
except BaseException:
    (out / "failed.txt").write_text(traceback.format_exc(), encoding="utf8")
    traceback.print_exc()
finally:
    app.close(exit_code=code)
