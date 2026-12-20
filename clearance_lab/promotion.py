"""Deploy only a qualified and identifiable V64 challenger, otherwise keep V46."""
from argparse import ArgumentParser
import math
from pathlib import Path

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import robot


def decide(a,b):
    for x in (a,b):
        if (x['trials']!=10 or any(type(x[k])!=int or not 0<=x[k]<=10
                for k in ('successes','breaches','early','executed')) or
                not math.isfinite(x['p95_ms']) or x['p95_ms']<=0.):
            raise ValueError('Invalid qualification block')
    veto = []
    if b['successes']<=a['successes']:
        veto.append('no_joint_gain')
    if b['successes']<7:
        veto.append('success_floor')
    if b['breaches']>a['breaches']:
        veto.append('more_breaches')
    if b['early'] or b['executed']!=10:
        veto.append('probe')
    if b['p95_ms']>=100.:
        veto.append('deadline')
    return dict(v46=a,full=b,active='v46' if veto else 'full',veto=veto)


def manifest(root):
    path = Path(__file__).resolve().parent
    code = [path/(stem+'.py') for stem in ('planner','probe','learn','search','robot','promotion')]
    code += [path.parent/k for k in ('budget_lab/learn.py','budget_lab/planner.py',
             'budget_lab/search.py','passage_lab/planner.py','terminal_lab/planner.py',
             'terminal_lab/backward.py','reach_lab/contact.py')]
    weights = [robot.MODEL,robot.SEED,robot.ONSET,robot.TERMINAL,robot.POLICY,
               robot.HARD,robot.UNIFORM,robot.EVENT,robot.VIABILITY,robot.PRIOR]
    return dict(hashes={p.relative_to(path.parent).as_posix():digest(p) for p in code+weights},
                qualification={s:digest(root/'qualify'/s/'manifest.json') for s in ('low','high')})


def active(root=robot.ROOT):
    try:
        record = read(root/'qualify/promotion.json')
        if record==dict(**decide(record['v46'],record['full']),**manifest(root)):
            return record['active']
    except (ValueError,TypeError,KeyError,OSError):
        pass
    return 'v46'


def qualify(root=robot.ROOT,publish=False):
    from .score import evaluate_both
    result = evaluate_both(root,'qualify')
    def metrics(r):
        return dict(trials=r['trials'],successes=r['successes'],breaches=r['breaches'],
                    early=r['probe']['any_early'],executed=r['probe']['executed'],
                    p95_ms=r['search']['p95_ms'])
    decision = decide(metrics(result['v46']),metrics(result['full']))
    profile = dict(**decision,**manifest(root))
    path = root/'qualify/promotion.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,profile)
    else:
        compare(profile,read(path),'V64 selection')
    if active(root)!=decision['active']:
        raise ValueError('Stale selection')
    print(decision)
    return profile


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=robot.ROOT)
    p.add_argument('--publish',action='store_true')
    qualify(**vars(p.parse_args()))
