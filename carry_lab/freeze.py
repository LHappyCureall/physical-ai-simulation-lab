"""Record the policy, inputs and scoring thresholds before collecting independent layouts."""
from argparse import ArgumentParser
from pathlib import Path
from object_lab.observations import digest
from pose_lab.audit import read,compare
from object_lab.score import save
from evidence_lab.freeze import snapshot as base
from brake_lab.promotion import source_digest
from . import robot

FILES = ['carry_franka.py','carry_branch.py','carry_replay.py','carry_impact.py']+[
    'carry_lab/'+p+'.py' for p in ('__init__','arm','robot','freeze','criteria','planner','branches',
    'contact','interventions','returns','returns_fit','routing','route_audit','records','score','changes',
    'release','replay','spin_rollout','impact','spin','spin_fit','axes','axes_fit','rebuild','rebuild_fit','spin_figure')]+[
    'steady_lab/sensing.py','steady_lab/interventions.py','repeat_lab/twins.py','repeat_lab/tails.py']
RECEIPTS = ['branches/audit.json',
            'returns/fit.json','world/fit.json','axes/fit.json','vision/fit.json']


def snapshot():
    inherited = base()
    return dict(sources=inherited['sources']|{p:source_digest(robot.ROOT.parents[1]/p) for p in FILES},
                weights=inherited['weights']|{p+'168':digest(getattr(robot,p)) for p in ('RETURNS','SPIN','AXES','BRIDGE')},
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
        compare(result,read(path),'V168 inputs')
    print('Sources, weights, receipts:',*[len(result[k]) for k in ('sources','weights','receipts')])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    freeze(**vars(cli.parse_args()))
