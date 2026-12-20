"""Additional diagnostic only. Keep the V64 acquisition and promotion path untouched."""
from functools import partial

from continual_lab import robot as v51
from object_lab.observations import digest
from pose_lab.audit import read
from . import learn, robot
from .score_protocol import FAMILIES, verify_schedule

MODEL = robot.ROOT/'learning/round2/candidate.npz'
LOG = MODEL.with_name('training.json')
MODES = ('full',)
ROLE = 'V63 rejected second update on V64 ablation layouts'


def protocol(block):
    if block!='ablate':
        raise ValueError('The extra candidate may only repeat the ablation schedule')
    verify_schedule(robot, block)
    _, splits, source = robot.protocol(block)
    return MODES,splits,source


def validate(model):
    record = read(LOG)
    retained, candidate = digest(robot.MODEL),digest(MODEL)
    if (record['stage']!='round2' or record['rollback']!=['policy_nll']
            or retained==candidate or digest(robot.SEED)!=retained
            or record['hashes']!={'candidate':candidate,'weights':retained}
            or digest(model)!=candidate):
        raise ValueError('Expected the rejected V63 round-two network and its rollback log')
    learn.load(model)


def checkpoints():
    return dict(policy=robot.POLICY,hard=robot.HARD,onset=robot.ONSET,v51=v51.MODEL,
                terminal=robot.TERMINAL,seed=robot.SEED,budget=robot.PREVIOUS,
                viability=robot.VIABILITY,retained=robot.MODEL,training=LOG)


def run(args):
    validate(args.model)
    if (args.split not in FAMILIES or args.studio or tuple(args.modes)!=MODES
            or args.count is not None or args.renders!=6):
        raise ValueError('Use one complete family and six renders without a studio camera')
    from passage_lab import servo
    from refine_lab.arm import collect
    from . import planner

    extra = {key+'_sha256':digest(path) for key,path in checkpoints().items()}
    extra.update(servo_hz=15,servo_low_hz=7.5,diagnostic=ROLE,
                 feedback='Target-first RGB-D after strokes and 7.5/15 Hz visual feedback.')
    collect(args,'ablate',planner,protocol,label='Shadow',select_servo=servo.select,
            shapes=partial(robot.arm_layout,block='ablate'),extra=extra)
