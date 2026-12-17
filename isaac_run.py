"""Launch with Isaac Sim's python.bat. Kit owns the process until app.close()."""
import argparse
import os
from pathlib import Path
import sys
import traceback

parser = argparse.ArgumentParser()
parser.add_argument("job", choices=["smoke", "run", "followup", "validate"])
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
args.out = args.out.resolve()
if args.job == "validate":
    if not (args.out / "replay.html").is_file():
        raise RuntimeError("Generate the replays before validation")
elif args.job == "followup":
    if not (args.out / "isaac_complete.txt").is_file() or any(args.out.glob("second_*")):
        raise RuntimeError("Expected a completed experiment without an existing follow-up")
else:
    args.out.mkdir(exist_ok=False, parents=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = sys.argv[:1]
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from isaacsim import AppFramework

root = Path(os.environ["ISAAC_PATH"])
app = AppFramework("ProbePush", [
    "--no-window", "--portable", "--portable-root", str(args.out / "kit"),
    "--ext-folder", str(root / "extscache"), "--ext-folder", str(root / "exts"),
    "--enable", "omni.kit.loop-isaac", "--enable", "omni.physx", "--enable", "omni.physx.tensors",
    "--/app/exts/registryEnabled=false", "--/app/renderer/enabled=false",
    "--/app/settings/persistent=false", "--/app/fastShutdown=true",
    "--/plugins/carb.tasking.plugin/threadCount=4",
    "--/plugins/omni.tbb.globalcontrol/maxThreadCount=4",
])
print("Isaac Sim AppFramework started", flush=True)

try:
    from probe_push.physx_backend import smoke, simulate
    if args.job == "smoke":
        smoke(args.out)
    elif args.job == "validate":
        from probe_push.usd_replay import validate_replays
        validate_replays(args.out)
    elif args.job == "followup":
        from probe_push.followup import train_followup
        train_followup(args.out, simulate)
    else:
        from probe_push.experiment import train_and_evaluate
        train_and_evaluate(args.out, simulate)
    marker = {"followup": "followup_complete.txt", "validate": "usd_complete.txt"}.get(
        args.job, "isaac_complete.txt")
    (args.out / marker).write_text("OK\n", encoding="utf8")
except BaseException:
    traceback.print_exc()
    (args.out / "failed.txt").write_text(traceback.format_exc(), encoding="utf8")
    raise
finally:
    app.close()
