"""Predeclare V172 scene eligibility and revoke a trial policy after an observed failure."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from repeat_lab.score import outcome
from . import robot


def eligible(fit):
    """A retained checkpoint may run in paired research even if it fails deployment checks."""
    block = fit['partitions']['holdout']
    return bool(fit['retention_ok'] and block['executions']>0
                and block['selected']>=block['baseline']
                and block['breaches']<=block['baseline_breaches']
                and block['floor']>=0. and block['return_gain']>=0.)


def qualify(rows,retained):
    if len(rows)!=6:
        raise ValueError('Require all six qualification pairs')
    wins = lost = 0
    for r in rows:
        a,b = r['v148'],r['full']
        wins += int(b['success'] and not a['success'])
        lost += int(a['success'] and not b['success'])
    def metrics(m):
        calls = [v for r in rows for v in r[m]['profile']]
        if not calls or not np.isfinite(calls).all() or min(calls)<=0.:
            raise ValueError('Missing or invalid decision times')
        return dict(passes=sum(r[m]['success'] for r in rows),
                    breaches=sum(r[m]['breach'] for r in rows),p95_ms=float(np.percentile(calls,95)))
    old,new = metrics('v148'),metrics('full')
    ok = (retained and not lost and new['passes']>=4 and new['breaches']<=old['breaches'] and new['p95_ms']<80.
          and (wins>0 or new['breaches']<old['breaches']))
    return dict(retained=retained,start='full' if ok else 'v148',wins=wins,lost=lost,baseline=old,candidate=new)


class Router:
    """Select before action and consume only the active outcome, never a shadow result."""
    def __init__(self,initial):
        if initial not in robot.PAIR:
            raise ValueError('Unknown controller')
        self.active = initial
        self.rows = []
        self.pending = None

    def select(self,case):
        if self.pending is not None or case!=len(self.rows):
            raise ValueError('Out-of-order request')
        self.pending = case
        return self.active

    def observe(self,success,breach):
        if self.pending is None or (success and breach):
            raise ValueError('Invalid outcome')
        old = self.active
        if old=='full' and (not success or breach):
            self.active = 'v148'
        self.rows.append(dict(case=self.pending,chosen=old,success=bool(success),breach=bool(breach),
                         rollback=old!=self.active,next=self.active))
        self.pending = None


def result(stem):
    with np.load(stem.with_suffix('.npz')) as z:
        return outcome(z['state'],z['goal'])


def schedule(root,publish=False):
    from .score import panel
    from .freeze import snapshot
    frozen = snapshot()
    compare(frozen,read(robot.ROOT/'freeze.json'),'pre-promotion policy')
    path = root/'eligibility.json'
    if publish and (path.exists() or any((root/k).exists() for k in ('paired','ablate','deploy'))):
        raise FileExistsError('Qualify before independent testing')
    receipt = {}
    for s in robot.FAMILIES:
        entries = panel(root,'gate',s,frozen['weights'])
        receipt[s] = qualify(entries,eligible(read(robot.ROOT/'returns/fit.json')))
        print(s,receipt[s]['start'],receipt[s]['candidate'])
    report = dict(eligibility=receipt,freeze=digest(robot.ROOT/'freeze.json'),
                  files={p.relative_to(root).as_posix():digest(p) for p in sorted((root/'gate').glob('*/*'))
                         if p.suffix in ('.npz','.json')})
    if publish:
        save(path,report)
    else:
        compare(report,read(path),'scene eligibility')
    return report


def initial(root,split):
    receipt = read(root/'eligibility.json')
    if receipt['freeze']!=digest(robot.ROOT/'freeze.json'):
        raise ValueError('Stale eligibility')
    return Router(receipt['eligibility'][split]['start'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    schedule(**vars(cli.parse_args()))
