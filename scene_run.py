"""Acquire RGB-D or evaluate instrumented mechanisms inside headless Isaac Sim."""
import argparse
import os
from pathlib import Path
import sys
import traceback


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=["capture", "physics", "mesh", "pull", "replay"])
    ap.add_argument("split", choices=["dev", "test"])
    ap.add_argument("--out", type=Path, required=True, help="New run directory")
    ap.add_argument("--predictions", type=Path, help="Reconstruction or V11 prediction directory")
    ap.add_argument("--film", action="store_true", help="Record the first set of probes")
    args = ap.parse_args()
    if args.task not in {"capture", "pull"} and not args.predictions:
        ap.error("Run reconstruction first and supply --predictions")
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.argv = sys.argv[:1]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, width=512, height=320,
        renderer="RayTracedLighting", anti_aliasing=0 if args.task in {"capture", "pull"} else 3,
        extra_args=[
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
            "--/app/asyncRendering=false", "--/app/hydraEngine/waitIdle=true",
            "--/app/updateOrder/checkForHydraRenderComplete=1000",
            "--/rtx/raytracing/maxBounces=2", "--/rtx/post/dlss/execMode=2",
        ]))
    code = 1
    try:
        from isaacsim.core.api import World
        import omni.usd
        from asset_lab.studio import setup
        world = World(stage_units_in_meters=1., physics_dt=1/120, rendering_dt=1/30,
                      device="cpu", backend="numpy")
        stage = omni.usd.get_context().get_stage()
        setup(stage)
        if args.task in {"pull", "replay"}:
            from scene_lab.motion_sim import run
            run(world, stage, args.split, dest,
                args.predictions.resolve() if args.task == "replay" else None)
        elif args.task == "capture":
            from scene_lab.capture import run
            run(world, stage, args.split, dest)
        elif args.task == "mesh":
            from scene_lab.mesh_probe import run
            run(world, stage, args.split, dest, args.predictions.resolve())
        else:
            from scene_lab.physics import run
            run(world, stage, args.split, dest, args.predictions.resolve(), args.film)
        (dest / "complete.txt").write_text("OK\n")
        code = 0
    except BaseException:
        (dest / "failed.txt").write_text(traceback.format_exc(), encoding="utf8")
        traceback.print_exc()
    finally:
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
