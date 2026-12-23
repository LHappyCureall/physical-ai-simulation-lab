"""Deploy only a qualified and identifiable V80 challenger, otherwise keep V46."""
from argparse import ArgumentParser
import math
from pathlib import Path

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import robot


def decide(a,b,wins,losses):
    """Require more evidence when more pairs disagree, before opening the test set."""
    n = 12
    for record in (a,b):
        if (record['trials']!=n or any(type(record[k])!=int or not 0<=record[k]<=n
            for k in ('successes','breaches','early','executed','fifth')) or
            bool(record['fifth'])!=(record['fifth_ms'] is not None) or
            (record['fifth'] and not 0.<record['fifth_ms']<math.inf)):
            raise ValueError('Invalid qualification data')
    if (min(wins,losses)<0 or wins+losses>n or wins-losses!=b['successes']-a['successes']
            or wins>b['successes'] or losses>a['successes']):
        raise ValueError('Impossible paired counts')
    # Uniform prior on the probability of winning a discordant pair.
    size = wins+losses+1
    confidence = sum(math.comb(size,i) for i in range(wins+1))/(2**size)
    veto = []
    if confidence<.80:
        veto.append('uncertain_paired_gain')
    if b['successes']<math.ceil(.65*n):
        veto.append('success_floor')
    if b['breaches']>a['breaches']:
        veto.append('more_breaches')
    if b['early'] or b['executed']!=n:
        veto.append('probe')
    if not 0.<b['p95_ms']<100.:
        veto.append('planning_deadline')
    if b['fifth']<3:
        veto.append('insufficient_fifth_searches')
    if b['fifth'] and b['fifth_ms']>=100.:
        veto.append('fifth_deadline')
    return dict(v46=a,full=b,wins=wins,losses=losses,probability=confidence,
                active='v46' if veto else 'full',veto=veto)


def manifest(root):
    path = Path(__file__).resolve().parent
    code = [path/(stem+'.py') for stem in ('planner','learn','search','robot','promotion','world','backward')]
    code += [path.parent/k for k in ('stage_lab/world.py','stage_lab/contact.py','stage_lab/backward.py','stage_lab/planner.py',
             'stage_lab/search.py','cycle_lab/library.py','cycle_lab/search.py','cycle_lab/world.py','budget_lab/learn.py','budget_lab/planner.py',
             'budget_lab/search.py','passage_lab/planner.py','terminal_lab/planner.py',
             'terminal_lab/backward.py','reach_lab/contact.py','clearance_lab/learn.py','clearance_lab/search.py','clearance_lab/probe.py')]
    weights = [robot.DRIVE,robot.v76.WORLD,robot.WORLD,robot.LIBRARY,robot.MODEL,robot.SEED,robot.ONSET,robot.TERMINAL,robot.POLICY,
               robot.HARD,robot.UNIFORM,robot.EVENT,robot.VIABILITY,robot.PRIOR]
    return dict(hashes={p.relative_to(path.parent).as_posix():digest(p) for p in code+weights},
                qualification={s:digest(root/'qualify'/s/'manifest.json') for s in ('low','high')})


def active(root=robot.ROOT):
    try:
        record = read(root/'qualify/promotion.json')
        if record==dict(**decide(record['v46'],record['full'],record['wins'],record['losses']),**manifest(root)):
            return record['active']
    except (TypeError,ValueError,KeyError,OSError):
        pass
    return 'v46'


def qualify(root=robot.ROOT,publish=False):
    from .score import evaluate_both
    result = evaluate_both(root,'qualify')
    def metrics(r):
        fifth = r['work']['by_push']['5']['search']
        return dict(fifth=fifth['decisions'],fifth_ms=fifth['p95_ms'],trials=r['trials'],successes=r['successes'],breaches=r['breaches'],
                    early=r['probe']['any_early'],executed=r['probe']['executed'],
                    p95_ms=r['all_calls']['p95_ms'])
    pairs = [(c['v46']['success'],c['full']['success']) for c in result['cases']]
    decision = decide(metrics(result['v46']),metrics(result['full']),
                      pairs.count((False,True)),pairs.count((True,False)))
    profile = dict(**decision,**manifest(root))
    path = root/'qualify/promotion.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,profile)
    else:
        compare(profile,read(path),'V80 selection')
    if active(root)!=decision['active']:
        raise ValueError('Stale selection')
    print(decision)
    return profile


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=robot.ROOT)
    p.add_argument('--publish',action='store_true')
    qualify(**vars(p.parse_args()))
