"""Freeze V140 before any independent qualification or test recording."""
from argparse import ArgumentParser
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from pivot_lab.freeze import ONLINE as PARENT
from . import robot,promotion

ONLINE = [*PARENT,'phase_franka.py','phase_deploy.py',
          *['phase_lab/'+s+'.py' for s in ('arm','planner','robot','criteria','promotion','freeze','fast',
             'contact_model','contact_data','contact_fit','contact','contact_risk','safe','safe_fit',
             'spin','spin_fit','spin_windows')]]
RECEIPTS = ('contact/fit.json','contact/strokes.npz','risk/fit.json','safe/fit.json',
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
        compare(result,read(path),'V140 inputs')
    print('Frozen files, weights, receipts:',len(ONLINE),len(result['weights']),len(RECEIPTS))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    freeze(**vars(cli.parse_args()))
