"""Record the policy, inputs and scoring thresholds before collecting independent layouts."""
from argparse import ArgumentParser
from pathlib import Path
from object_lab.observations import digest
from pose_lab.audit import read,compare
from object_lab.score import save
from repeat_lab.freeze import ONLINE, FILES as INHERITED, snapshot as base
from brake_lab.promotion import source_digest
from . import robot

FILES = ['belief_franka.py','belief_branch.py']+[
    'belief_lab/'+p+'.py' for p in ('__init__','arm','robot','freeze','criteria','planner','forks','returns','returns_fit',
    'records','score','release','replay','spin_rollout','sensing','joint','joint_fit','vision','vision_fit','spin','spin_fit','spin_windows')]
RECEIPTS = ['world/calibration.npz','world/calibration.json']+[
    p+'/fit.json' for p in ('returns','joint','vision','world')]


def snapshot():
    return dict(sources={p:source_digest(robot.ROOT.parents[1]/p) for p in [*ONLINE,*INHERITED,*FILES]},
                weights=base()['weights']|{p+'152':digest(getattr(robot,p)) for p in ('RETURNS','SPIN','VISION','JOINT')},
                receipts={p:digest(robot.ROOT/p) for p in RECEIPTS},
                starts=robot.independence())


def freeze(publish=False):
    result = snapshot()
    path = robot.ROOT/'freeze.json'
    if publish:
        if path.exists() or any((robot.ROOT/b).exists() for b in ('gate','paired','ablate')):
            raise FileExistsError('Freeze before testing')
        save(path,result)
    else:
        compare(result,read(path),'V152 inputs')
    print('Sources, weights, receipts:',*[len(result[k]) for k in ('sources','weights','receipts')])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    freeze(**vars(cli.parse_args()))
