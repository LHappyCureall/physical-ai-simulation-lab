"""Record the policy, inputs and scoring thresholds before collecting independent layouts."""
from argparse import ArgumentParser
from pathlib import Path
from object_lab.observations import digest
from pose_lab.audit import read,compare
from object_lab.score import save
from pulse_lab.freeze import snapshot as base
from brake_lab.promotion import source_digest
from . import robot

FILES = ['regain_'+k+'.py' for k in ('franka','branch','replay','impact')]+[
    p.relative_to(robot.ROOT.parents[1]).as_posix()
    for p in sorted(Path(__file__).resolve().parent.glob('*.py'))]
RECEIPTS = ['branches/audit.json','returns/fit.json','world/fit.json','side/fit.json',
            'side/branches.json','runout/fit.json','runout/proposals.json']


def snapshot():
    inherited = base()
    return dict(sources=inherited['sources']|{p:source_digest(robot.ROOT.parents[1]/p) for p in FILES},
                weights=inherited['weights']|{p+'176':digest(getattr(robot,p)) for p in ('RETURNS','SPIN')} |
                        {'RUNOUT173':digest(robot.ROOT/'runout/weights.npz'),
                         'SIDE174':digest(robot.ROOT/'side/weights.npz')},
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
        compare(result,read(path),'V176 inputs')
    print('Sources, weights, receipts:',*[len(result[k]) for k in ('sources','weights','receipts')])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    freeze(**vars(cli.parse_args()))
