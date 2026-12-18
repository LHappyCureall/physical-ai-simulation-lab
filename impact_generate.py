"""Collect V13 interacting-body trajectories with Isaac Sim headless CPU PhysX."""
import argparse
import os
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--graph", action="store_true", help="V14 simultaneous-contact scenes")
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=48, help="Simultaneous arenas")
    parser.add_argument("--smoke", action="store_true", help="First three worlds per split")
    args = parser.parse_args()
    allowed = ('train', 'val', 'test', 'rapid', 'star' if args.graph else 'crowded')
    if not set(args.splits) <= set(allowed):
        parser.error(f"Select from {allowed}")
    if not 1 <= args.batch_size <= 256 or len(set(args.splits)) != len(args.splits):
        parser.error("Use distinct splits and 1 to 256 arenas per batch")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.argv = sys.argv[:1]
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    app = None
    try:
        from isaacsim import AppFramework
        root = Path(os.environ["ISAAC_PATH"])
        app = AppFramework("ImpactLab", [
            "--no-window", "--portable", "--portable-root", str(out / "kit"),
            "--ext-folder", str(root / "extscache"), "--ext-folder", str(root / "exts"),
            "--enable", "omni.kit.loop-isaac", "--enable", "omni.physx", "--enable", "omni.physx.tensors",
            "--/app/exts/registryEnabled=false", "--/app/renderer/enabled=false",
            "--/app/settings/persistent=false", "--/app/fastShutdown=true",
            "--/plugins/carb.tasking.plugin/threadCount=4",
            "--/plugins/omni.tbb.globalcontrol/maxThreadCount=4",
        ])
        from impact_lab.physx import generate
        kwargs = {}
        if args.graph:
            from graph_lab.protocol import SPLITS, sample
            kwargs.update(layouts=SPLITS, sampler=sample)
        generate(out, args.splits, args.batch_size, args.smoke, **kwargs)
        (out / "complete.txt").write_text("OK\n", encoding="utf8")
    except BaseException:
        (out / "failed.txt").write_text(traceback.format_exc(), encoding="utf8")
        traceback.print_exc()
        raise
    finally:
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
