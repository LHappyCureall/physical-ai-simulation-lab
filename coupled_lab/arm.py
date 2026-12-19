"""Time only the planner calls. Capture control and sensing with the existing V22 bench."""
import hashlib
import json
import sys
from time import perf_counter

from pose_lab.arm import _save
from spatial_lab.arm import run as _run
from . import planner
from .planner import load_models
from .robot import V22_WEIGHTS, V23_WEIGHTS, arm_layout, robot


def plan(*args):
    start = perf_counter()
    result = planner.plan(*args)
    result['planning_ms'] = (perf_counter()-start)*1000
    return result


def run(args):
    digest = hashlib.sha256(V23_WEIGHTS.read_bytes()).hexdigest()
    _run(args, controller=sys.modules[__name__], layouts=robot, shapes=arm_layout,
         studio='joint', baseline=V22_WEIGHTS, digest_key='v22_sha256')
    path = args.out/'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf8'))
    manifest.update(v23_sha256=digest, timing='Planner wall time per decision in ms, excluding RGB-D and control')
    _save(path, manifest)
