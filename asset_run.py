"""One headless Isaac Sim session per asset, with a fresh output directory."""
import argparse
import os
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=["canopy", "player", "pepper", "catalog", "bay"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--passes", type=int, choices=range(2, 10), default=4)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.argv = sys.argv[:1]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, width=512, height=288,
        renderer="RayTracedLighting", anti_aliasing=3, extra_args=[
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
            "--/app/asyncRendering=false", "--/app/hydraEngine/waitIdle=true",
            "--/app/updateOrder/checkForHydraRenderComplete=1000",
            "--/rtx/raytracing/maxBounces=2", "--/rtx/post/dlss/execMode=2",
        ]))
    code = 1
    try:
        from asset_lab.studio import run
        run(args.asset, out, args.passes)
        (out / "complete.txt").write_text("OK\n")
        code = 0
    except BaseException:
        (out / "failed.txt").write_text(traceback.format_exc(), encoding="utf8")
        traceback.print_exc()
    finally:
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
