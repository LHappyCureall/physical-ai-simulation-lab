"""Post-evaluation analysis of hidden-neighbor alerts. No policy decisions use this table."""
from argparse import ArgumentParser
import numpy as np
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from repeat_lab.score import outcome
from carry_lab.robot import ROOT


def first_alert(events,ticks):
    first = None
    cursor = 0
    for group in events:
        latched = False
        for event in group:
            latched |= event['shadow_brake']
            if latched!=event['shadow_stop']:
                raise ValueError('Inconsistent drift guard')
            if first is None and latched:
                first = int(ticks[cursor])
            cursor += 1
    if cursor!=len(ticks):
        raise ValueError('Unmatched image times')
    return first


def analyze(root):
    sources = read(root/'scores/sources.json')
    cases = read(root/'scores/paired.json')['cases']
    if len(cases)!=108 or len({r['full']['probe'] for r in cases})!=108:
        raise ValueError('Missing or duplicate layouts')
    rows = []
    for row in cases:
        s,i = row['split'],row['case']
        key = f'paired/{s}/full-{i:03d}'
        for suffix in ('.json','.npz'):
            if digest(root/(key+suffix))!=sources[key+suffix]:
                raise ValueError('Modified sensor trace')
        log = read(root/(key+'.json'))
        with np.load(root/(key+'.npz')) as trace:
            alert = first_alert(log['events'],trace['servo_ticks'])
            breach = outcome(trace['state'],trace['goal'])['first_breach']
            alerts = [int(t) for e,t in zip((e for g in log['events'] for e in g),
                                              trace['servo_ticks'],strict=True) if e['shadow_brake']]
            stops = trace['ticks']
            same = None
            if breach is not None:
                k = np.searchsorted(stops,breach,side='right')-1
                same = next((t for t in alerts if stops[k]<=t<breach),None)
        if breach!=row['full']['first_breach']:
            raise ValueError('Inconsistent threshold crossing')
        ticks = None if breach is None or alert is None else breach-alert
        rows.append(dict(split=s,case=i,alert=alert,breach=breach,lead_ticks=ticks,same_stroke_early=same,
                         lead_ms=None if ticks is None else 1000.*ticks/240.))
    counts = dict(alerts=sum(r['alert'] is not None for r in rows),
                  breaches=sum(r['breach'] is not None for r in rows),
                  early=sum(r['lead_ticks'] is not None and r['lead_ticks']>0 for r in rows),
                  same_stroke_early=sum(r['same_stroke_early'] is not None for r in rows),
                  late=sum(r['lead_ticks'] is not None and r['lead_ticks']<=0 for r in rows),
                  silent=sum(r['breach'] is not None and r['alert'] is None for r in rows))
    return dict(counts=counts,rows=rows,sources=digest(root/'scores/sources.json'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    dest = ROOT/'scores/alerts.json'
    result = analyze(ROOT)
    if cli.parse_args().publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest,result)
    else:
        compare(result,read(dest),'first alert timing')
    print(result['counts'])
