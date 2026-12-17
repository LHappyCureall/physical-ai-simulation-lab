"""Launch with Isaac Sim's python.bat to generate action-conditioned trajectories."""
import argparse
import math
import os
from pathlib import Path
import sys
import traceback

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--scale", type=float, default=1., help="Multiply all split counts")
parser.add_argument("--smoke", action="store_true", help="Generate three worlds per split and body count")
parser.add_argument("--batch-size", type=int, default=64)
args = parser.parse_args()
if not math.isfinite(args.scale) or args.scale <= 0 or not 1 <= args.batch_size <= 64:
    parser.error("Use a positive scale and a batch size between 1 and 64")
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = sys.argv[:1]
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
from isaacsim import AppFramework

root = Path(os.environ["ISAAC_PATH"])
app = AppFramework("WorldLab", [
    "--no-window", "--portable", "--portable-root", str(out / "kit"),
    "--ext-folder", str(root / "extscache"), "--ext-folder", str(root / "exts"),
    "--enable", "omni.kit.loop-isaac", "--enable", "omni.physx", "--enable", "omni.physx.tensors",
    "--/app/exts/registryEnabled=false", "--/app/renderer/enabled=false",
    "--/app/settings/persistent=false", "--/app/fastShutdown=true",
    "--/plugins/carb.tasking.plugin/threadCount=4",
    "--/plugins/omni.tbb.globalcontrol/maxThreadCount=4",
])
try:
    from world_lab.physx import generate
    generate(out, args.scale, args.smoke, args.batch_size)
    (out / "isaac_complete.txt").write_text("OK\n", encoding="utf8")
except BaseException:
    traceback.print_exc()
    (out / "failed.txt").write_text(traceback.format_exc(), encoding="utf8")
    raise
finally:
    app.close()
