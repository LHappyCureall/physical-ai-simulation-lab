"""Record the policy, inputs and scoring thresholds before collecting independent layouts."""
from argparse import ArgumentParser
from pathlib import Path
from object_lab.observations import digest
from pose_lab.audit import read,compare
from object_lab.score import save
from carry_lab.freeze import snapshot as base
from brake_lab.promotion import source_digest
from . import robot

FILES = ['pulse_franka.py','pulse_branch.py','pulse_replay.py','pulse_impact.py','pulse_clock.py','pulse_stop.py']+[
    'pulse_lab/'+p+'.py' for p in ('__init__','arm','robot','freeze','criteria','planner','branches',
    'clock','clock_fit','stop','stop_fit','interventions','returns','returns_fit','routing','route_audit','records','score','changes',
    'release','replay','spin_rollout','impact','spin','spin_fit','spin_figure','spin_repeat','isolate','clock_pair','effects')]+[
    'steady_lab/sensing.py','steady_lab/interventions.py','repeat_lab/twins.py','repeat_lab/tails.py']
RECEIPTS = ['branches/audit.json',
            'returns/fit.json','world/fit.json','stop/alerts.json','clock/fit.json',
            'world/repeated.json','isolate/audit.json','images/pairs.json']


def snapshot():
    inherited = base()
    return dict(sources=inherited['sources']|{p:source_digest(robot.ROOT.parents[1]/p) for p in FILES},
                weights=inherited['weights']|{p+'172':digest(getattr(robot,p)) for p in ('RETURNS','SPIN')} |
                        {'CLOCK170':digest(robot.ROOT/'clock/clock.npz')},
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
        compare(result,read(path),'V172 inputs')
    print('Sources, weights, receipts:',*[len(result[k]) for k in ('sources','weights','receipts')])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    freeze(**vars(cli.parse_args()))
