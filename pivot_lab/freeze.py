"""Freeze V136 before any independent qualification or test recording."""
from argparse import ArgumentParser
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from focus_lab.freeze import ONLINE as PARENT
from . import robot,promotion

ONLINE = [*PARENT,'pivot_franka.py','pivot_branch.py','pivot_deploy.py',
          *['pivot_lab/'+s+'.py' for s in ('arm','planner','robot','criteria','promotion',
             'freeze','fast','actor','actor_train','lateral_control','spin','spin_fit','spin_windows',
             'branches')]]
RECEIPTS = ('learning/training.json','branches/audit.json','lateral/fit.json',
            'world/calibration.json','world/calibration.npz','world/fit.json')


def freeze(publish=False,root=robot.ROOT):
    result = dict(sources={p:promotion.source_digest(root.parents[1]/p) for p in ONLINE},
                  weights=promotion.assets(),learning={p:digest(root/p) for p in RECEIPTS})
    path = root/'freeze.json'
    if publish:
        if path.exists() or any((root/b).exists() for b in ('gate','paired','ablate')):
            raise FileExistsError('Freeze before testing')
        save(path,result)
    else:
        compare(result,read(path),'V136 inputs')
    print('Frozen files, weights, receipts:',len(ONLINE),len(result['weights']),len(RECEIPTS))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    freeze(**vars(cli.parse_args()))
