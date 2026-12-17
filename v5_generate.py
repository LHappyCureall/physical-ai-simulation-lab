"""Generate independent planar collision scenes via Isaac Sim's python.bat."""
import argparse
import os
from pathlib import Path
import sys
import traceback

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", required=True, type=Path)
parser.add_argument("--smoke", action="store_true", help="Eight worlds per split")
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--confirm",action="store_true",help="Separate confirmation cohort only")
args = parser.parse_args()
if not 1 <= args.batch_size <= 64:
    parser.error("Choose a batch size from 1 to 64")
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = sys.argv[:1]
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
from isaacsim import AppFramework

root = Path(os.environ["ISAAC_PATH"])
app = AppFramework("VisualLab", [
    "--no-window", "--portable", "--portable-root", str(out / "kit"),
    "--ext-folder", str(root / "extscache"), "--ext-folder", str(root / "exts"),
    "--enable", "omni.kit.loop-isaac", "--enable", "omni.physx", "--enable", "omni.physx.tensors",
    "--/app/exts/registryEnabled=false", "--/app/renderer/enabled=false",
    "--/app/settings/persistent=false", "--/app/fastShutdown=true",
    "--/plugins/carb.tasking.plugin/threadCount=4",
    "--/plugins/omni.tbb.globalcontrol/maxThreadCount=4",
])
try:
    from visual_lab.physx import generate
    generate(out, smoke=args.smoke, batch_size=args.batch_size, confirm=args.confirm)
    (out / "isaac_complete.txt").write_text("OK\n", encoding="utf8")
except BaseException:
    traceback.print_exc()
    (out / "failed.txt").write_text(traceback.format_exc(), encoding="utf8")
    raise
finally:
    app.close()
