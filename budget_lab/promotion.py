"""Conditional installation of a frozen challenger, using development layouts only."""
from argparse import ArgumentParser
from pathlib import Path
import math

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import robot


def decide(a,b):
    if any(x['trials']!=8 or not 0<=x['successes']<=8 or not 0<=x['breaches']<=8
           or not 0<x['p95_ms'] or not math.isfinite(x['p95_ms']) for x in (a,b)):
        raise ValueError('Incomplete qualification')
    veto = []
    if b['successes']<=a['successes']:
        veto.append('no_joint_gain')
    if b['breaches']>a['breaches']:
        veto.append('more_breaches')
    if b['p95_ms']>=100.:
        veto.append('deadline')
    return dict(v46=a,full=b,active='v46' if veto else 'full',veto=veto)


def manifest(root):
    folder = Path(__file__).resolve().parent
    code = [folder/(name+'.py') for name in ('planner','learn','search','robot')]
    code += [folder.parent/(name+'/planner.py') for name in ('terminal_lab','passage_lab')]
    data = [robot.MODEL,robot.ONSET,robot.TERMINAL,robot.POLICY,robot.SEED]
    return dict(hashes={p.relative_to(folder.parent).as_posix():digest(p) for p in code+data},
                qualification={s:digest(root/'qualify'/s/'manifest.json') for s in ('low','high')})


def active(root=robot.ROOT):
    try:
        loaded = read(root/'qualify/promotion.json')
        result = decide(loaded['v46'],loaded['full'])
        if {**result,**manifest(root)}==loaded:
            return result['active']
    except (OSError,KeyError,TypeError,ValueError):
        pass
    return 'v46'


def qualify(root=robot.ROOT,publish=False):
    from .score import evaluate_both
    result = evaluate_both(root,'qualify')
    rows = []
    for m in ('v46','full'):
        totals = result[m]
        rows.append(dict(trials=totals['trials'],successes=totals['successes'],
                         breaches=totals['breaches'],p95_ms=totals['search']['p95_ms']))
    profile = {**decide(*rows),**manifest(root)}
    path = root/'qualify/promotion.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,profile)
    else:
        compare(profile,read(path),'V59 gate')
    if active(root)!=profile['active']:
        raise ValueError('Stale policy profile')
    print(decide(*rows))
    return profile


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=robot.ROOT)
    p.add_argument('--publish',action='store_true')
    qualify(**vars(p.parse_args()))
