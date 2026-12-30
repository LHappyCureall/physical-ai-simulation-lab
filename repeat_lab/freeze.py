"""Record the policy, inputs and scoring thresholds before collecting independent layouts."""
from argparse import ArgumentParser
from pathlib import Path
from object_lab.observations import digest
from pose_lab.audit import read,compare
from object_lab.score import save
from brake_lab.freeze import ONLINE
from brake_lab.promotion import source_digest,assets
from . import robot

FILES = ['repeat_franka.py','repeat_restart.py','repeat_cold.py','repeat_prefix.py']+[
    'repeat_lab/'+p+'.py' for p in ('__init__','reset','cold','prefix','prefix_audit','tapes','tape_audit','arm','robot',
    'freeze','criteria','planner','budget','credit','credit_fit','early','early_fit','lateral',
    'lateral_fit','lateral_data','spin','spin_fit','spin_windows')]
RECEIPTS = ['tapes.json','prefix.json','world/calibration.npz','world/calibration.json']+[
    p+'/fit.json' for p in ('credit','lateral','early','world')]


def snapshot():
    return dict(sources={p:source_digest(robot.ROOT.parents[1]/p) for p in [*ONLINE,*FILES]},
                weights=assets()|{p+'148':digest(getattr(robot,p)) for p in ('CREDIT','SPIN','LATERAL','EARLY')},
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
        compare(result,read(path),'V148 inputs')
    print('Sources, weights, receipts:',*[len(result[k]) for k in ('sources','weights','receipts')])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    freeze(**vars(cli.parse_args()))
