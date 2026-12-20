"""Automatic policy selection on eight fresh qualification resets only."""
from argparse import ArgumentParser
import math
from pathlib import Path
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import robot


def decision(incumbent,challenger):
    if any(q['trials']!=8 or not 0<=q['successes']<=8 or not 0<=q['breaches']<=8
           or not math.isfinite(q['p95_ms']) or q['p95_ms']<=0 for q in (incumbent,challenger)):
        raise ValueError('Incomplete policy qualification')
    veto = []
    if challenger['successes']<=incumbent['successes']:
        veto.append('no_joint_gain')
    if challenger['breaches']>incumbent['breaches']:
        veto.append('more_neighbor_breaches')
    if challenger['p95_ms']>=120.:
        veto.append('deadline')
    return dict(v46=incumbent,full=challenger,active='v46' if veto else 'full',veto=veto)


def fingerprints():
    from continual_lab import robot as v51
    base = Path(__file__).parent
    return {p.relative_to(base.parent).as_posix():digest(p)
            for p in (robot.MODEL,robot.ONSET,robot.POLICY,v51.MODEL,base/'backward.py',
                      base/'planner.py',base/'onset.py',base/'robot.py',base.parent/'passage_lab/planner.py')}


def qualify(root=robot.ROOT,*,publish=False):
    from .score import evaluate_both
    study = evaluate_both(root,'qualify')
    def totals(mode):
        r = study[mode]
        return dict(trials=r['trials'],successes=r['successes'],breaches=r['breaches'],
                    p95_ms=r['search']['p95_ms'])
    result = decision(totals('v46'),totals('full'))
    result.update(models=fingerprints(),protocol='qualify',evidence={
        s:digest(root/'qualify'/s/'manifest.json') for s in ('low','high')})
    path = root/'qualify'/'promotion.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,result)
    else:
        compare(result,read(path),'V55 automatic promotion')
    return result


def active(root=robot.ROOT):
    """Resolve the installed mode, falling back to V46 on missing or stale evidence."""
    try:
        record = read(root/'qualify'/'promotion.json')
        expected = decision(record['v46'],record['full'])
        if (record['models']==fingerprints() and record['protocol']=='qualify'
                and all(record[k]==v for k,v in expected.items())
                and all(record['evidence'][s]==digest(root/'qualify'/s/'manifest.json')
                        for s in ('low','high'))):
            return expected['active']
    except (OSError,KeyError,TypeError,ValueError):
        pass
    return 'v46'


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    print(qualify(publish=args.publish))
    print('Installed controller:',active())
