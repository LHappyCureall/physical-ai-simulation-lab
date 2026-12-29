"""Bind the exact models, online decisions and evaluation criteria before launching the gate."""
from argparse import ArgumentParser
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import robot,promotion

ONLINE = ['finale_lab/dispatch.cpp','finale_lab/dispatch.py','passage_lab/branch.py',
          'fidelity_lab/native.py','fidelity_lab/contact.cpp','finale_franka.py','refine_lab/arm.py','passage_lab/planner.py',
          'lateral_lab/planner.py','tandem_lab/planner.py','lateral_lab/actions.py',
          'rescue_lab/planner.py','vector_lab/sweep.py','vector_lab/planner.py',
          'reserve_lab/servo.py','reserve_lab/planner.py','reserve_lab/spin.py',
          'reserve_lab/lift.py','reserve_lab/reach.py',
          *['finale_lab/'+s+'.py' for s in ('robot','planner','servo','value','tip',
            'spin','checkpoint','arm','criteria','branches','branch_audit','promotion')]]


ONLINE += ['guard_franka.py',*['guard_lab/'+s+'.py' for s in
           ('robot','planner','servo','early','spin','branches','checkpoint','arm','criteria','promotion')]]


def freeze(publish=False):
    root = robot.ROOT
    result = dict(sources={p:promotion.source_digest(root.parents[1]/p) for p in ONLINE},weights=promotion.assets(),
                  learning={p:digest(root/p) for p in ('learning/training.json','checkpoints/audit.json',
                      'world/calibration.json','world/calibration.npz','world/fit.json',
                      'world/uniform.json','world/uniform.npz')})
    path = root/'freeze.json'
    if publish:
        if path.exists() or any((root/b).exists() for b in ('gate','paired','ablate')):
            raise FileExistsError('Freeze before testing')
        save(path,result)
    else:
        compare(result,read(path),'V124 inputs')
    print(len(result['sources']),len(result['weights']),result['learning'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    freeze(**vars(cli.parse_args()))
