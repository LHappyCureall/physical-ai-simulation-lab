"""Record the policy, inputs and scoring thresholds before collecting independent layouts."""
from argparse import ArgumentParser
from pathlib import Path
from object_lab.observations import digest
from pose_lab.audit import read,compare
from object_lab.score import save
from belief_lab.freeze import ONLINE, INHERITED, FILES as V152, snapshot as base
from brake_lab.promotion import source_digest
from . import robot

FILES = ['steady_franka.py','steady_branch.py','steady_replay.py']+[
    'steady_lab/'+p+'.py' for p in ('__init__','arm','robot','freeze','criteria','planner','branches',
    'contact','interventions','returns','returns_fit','routing','route_audit','records','score','changes',
    'release','replay','spin_rollout','sensing','vision','vision_fit','vision_noise','spin','spin_fit','spin_windows')]
RECEIPTS = ['branches/audit.json','world/calibration.npz','world/calibration.json']+[
    p+'/fit.json' for p in ('returns','vision','world')]


def snapshot():
    return dict(sources={p:source_digest(robot.ROOT.parents[1]/p) for p in [*ONLINE,*INHERITED,*V152,*FILES]},
                weights=base()['weights']|{p+'156':digest(getattr(robot,p)) for p in ('RETURNS','SPIN','VISION')},
                receipts={p:digest(robot.ROOT/p) for p in RECEIPTS},
                starts=robot.independence())


def freeze(publish=False):
    result = snapshot()
    path = robot.ROOT/'freeze.json'
    if publish:
        if path.exists() or any((robot.ROOT/b).exists() for b in ('gate','paired','ablate','deploy')):
            raise FileExistsError('Freeze before testing')
        save(path,result)
    else:
        compare(result,read(path),'V156 inputs')
    print('Sources, weights, receipts:',*[len(result[k]) for k in ('sources','weights','receipts')])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    freeze(**vars(cli.parse_args()))
