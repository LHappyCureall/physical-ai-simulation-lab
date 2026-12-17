"""Render recorded PhysX worlds in an RTX atlas. No physics stepping here."""
import argparse
from pathlib import Path
import sys
import traceback
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out",required=True,type=Path)
parser.add_argument("--data",type=Path)
parser.add_argument("--smoke",action="store_true")
parser.add_argument("--renders",type=int,default=5)
args=parser.parse_args()
if not (args.smoke or args.data):
    parser.error("Specify --data for a full render")
out=args.out.resolve()
data=args.data.resolve() if args.data else None
out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.argv=sys.argv[:1]
from isaacsim import SimulationApp

app=SimulationApp(dict(headless=True,multi_gpu=False,width=512,height=288,
    renderer="RayTracedLighting",anti_aliasing=0,extra_args=[
    "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
    "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
    "--/app/asyncRendering=false","--/app/hydraEngine/waitIdle=true",
    "--/app/updateOrder/checkForHydraRenderComplete=1000",
    "--/rtx/raytracing/maxBounces=1","--/rtx/reflections/enabled=false",
    "--/rtx/ambientOcclusion/enabled=false"]))
status=1
try:
    from visual_lab.atlas import render
    render(data,out,args.smoke,args.renders)
    (out/"complete.txt").write_text("OK\n")
    status=0
except BaseException:
    (out/"failed.txt").write_text(traceback.format_exc(),encoding="utf8")
    traceback.print_exc()
finally:
    app.close(exit_code=status)
