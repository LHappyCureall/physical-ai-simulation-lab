"""V176. Measure components from the three controllers sharing each physical probe."""
from argparse import ArgumentParser
from math import comb
from pathlib import Path
import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from pulse_lab import clock
from . import robot,impact


def paired(rows,control):
    pairs = [(r['full']['success'],r[control]['success']) for r in rows]
    wins = sum(a and not b for a,b in pairs)
    losses = sum(b and not a for a,b in pairs)
    n = wins+losses
    p = min(1., 2.*sum(comb(n,j) for j in range(1+min(wins,losses)))/2**n)
    return dict(wins=wins,losses=losses,exact_p=p,
                extra_breaches=sum(r['full']['breach'] and not r[control]['breach'] for r in rows),
                avoided_breaches=sum(r[control]['breach'] and not r['full']['breach'] for r in rows))


def timings(log,z):
    if len(log['actions'])<2 or not log['events'][1]:
        return None
    from carry_lab.planner import extra_ticks
    e = log['events'][1]
    base = [r['tick'] for r in e if not r['extra_frame']]
    supplied = {r['tick'] for r in e if r['extra_frame']}
    cmd = z['actions'][1]
    original = extra_ticks(base,cmd[4]) if e[0]['refresh_requested'] else set()
    moved = clock.allocate(base,original,cmd,log['plans'][1])
    if moved!=supplied or len(moved)!=len(original) or (moved-original)!={r['tick'] for r in e if r['retimed']}:
        raise ValueError('Mismatched camera budget')
    if not original:
        return None
    t0 = int(z['servo_ticks'][0])-e[0]['tick']
    touch = np.flatnonzero(z['paddle'][t0:int(z['ticks'][2])].sum(1)>.0001)
    def delay(offsets):
        return next((int(t-touch[0]-1) for t in sorted(set(base)|offsets)
                      if len(touch) and t>touch[0]),None)
    return dict(base=base,midpoint=sorted(original),timed=sorted(moved),
                contact=int(touch[0])+1 if len(touch) else None,
                before_ticks=delay(original),after_ticks=delay(moved))


def recoveries(log):
    steps = []
    for j,p in enumerate(log['plans'][1:],1):
        info = p['regain']
        hint = info['topup']
        chosen = log['actions'][j] if j<len(log['actions']) else None
        event = log['events'][j-1]
        braked = bool(event and event[-1]['stop_latched'])
        if hint.get('request') and not braked:
            raise ValueError('Recovery request without brake')
        def status(options):
            inserted = [x for x in options if x in info['added']]
            return dict(generated=len(options),screened=len(inserted),executed=chosen in inserted)
        outcome = impact.choices(p)
        rows = p.get('descent128',{}).get('rows',[])
        credited = 0
        eligible = [i for i,r in enumerate(rows) if r and not r['blocked']]
        prior = min(eligible,key=lambda i:rows[i]['total_m']-rows[i]['world175_m'],default=None)
        for r in rows:
            if not r:
                continue
            b = r['rl']['branch']
            if b['push']!=j+1:
                raise ValueError('Misassigned stage')
            if b['change']>0.:
                if (r['blocked'] or b['restricted'] or b['return_mean']<=0. or
                        b['actor']<=0. or b['excess']<=0. or b['reason']!='credit'):
                    raise ValueError('Paid outside safety or support')
                credited += 1
        moved = bool(outcome and outcome['full']!=outcome['norl'])
        steps.append(dict(push=j+1,braked=braked,requested=hint.get('request',False),
                          confirmed=hint.get('confirmed',False),eligible=info['active'],
                          topup=status(hint['commands']),side=status(info['side']),
                          edge_changed=bool(outcome and prior!=outcome['full']),
                          credited=credited,reranked=moved,survived=moved and outcome['survived']))
    return steps


def audit(root,publish=False):
    src = root/'scores/paired.json'
    cases = read(src)['cases']
    if len(cases)!=108 or len({r['full']['probe'] for r in cases})!=108:
        raise ValueError('Expected 108 independent matched probes')
    rows = []
    for r in cases:
        s,i = r['split'],r['case']
        folder = root/'paired'/s
        if len({r[m]['probe'] for m in robot.TRIO})!=1:
            raise ValueError('Probe mismatch')
        record = read(folder/f'full-{i:03d}.json')
        with np.load(folder/f'full-{i:03d}.npz') as z:
            timing = timings(record,z)
            path = z.get('brake_path',np.empty((0,5)))
        events = [e for batch in record['events'] for e in batch]
        rows.append(dict(split=s,case=i,recoveries=recoveries(record),timing=timing,braked=bool(len(path)),
                         max_cut_mm=float(path[:,4].max()) if len(path) else 0.,
                         warnings=sum(e['stop_alarm'] for e in events),
                         exposures=len(events),extra=sum(e['extra_frame'] for e in events),
                         moved=sum(e['retimed'] for e in events)))
    clocks = [r['timing'] for r in rows if r['timing']]
    valid = [r for r in clocks if None not in (r['before_ticks'],r['after_ticks'])]
    def mean(group,key):
        return float(np.mean([v[key] for v in group])*1000./240.) if group else None
    summary = dict(braked=sum(r['braked'] for r in rows),moved=sum(r['moved'] for r in rows),
                   extra=sum(r['extra'] for r in rows),requested=len(clocks),matched=len(valid),
                   mid_wait_ms=mean(valid,'before_ticks'),new_wait_ms=mean(valid,'after_ticks'))
    steps = [p for r in rows for p in r['recoveries']]
    for k in ('confirmed','requested','eligible'):
        summary[k] = sum(p[k] for p in steps)
    for k in ('topup','side'):
        summary[k] = {v:sum(p[k][v] for p in steps) for v in ('generated','screened','executed')}
    summary['by_push'] = {str(j):{v:sum(p[v] for p in steps if p['push']==j)
                                  for v in ('credited','edge_changed','reranked','survived')} for j in range(2,6)}
    report = dict(source=digest(src),summary=summary,rows=rows,
                  comparisons={k:paired(cases,k) for k in ('v148','v172')})
    dest = root/'scores/effects.json'
    if publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest,report)
    else:
        compare(report,read(dest),'V176 measured effects')
    print(report['comparisons'],summary)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
