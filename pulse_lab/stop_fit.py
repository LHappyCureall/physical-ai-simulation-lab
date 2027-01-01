"""V169. Replay archived RGB-D alerts and audit physical execution separately."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from carry_lab.axes_fit import records,strokes
from carry_lab.rebuild import Tracker,WEIGHTS
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from repeat_lab.score import outcome
from steady_lab.vision import WEIGHTS as FILTER
from .stop import Stop,reconstruct,verify_path,HZ

ROOT = Path(__file__).resolve().parents[1]/'reference/pulse'


def diagnostics(meta,z,*,live=False):
    """Condition on recorded images. Future measurements supply only evaluation labels."""
    breach = outcome(z['state'],z['goal'])['first_breach']
    index = 0
    rows = []
    for k,cmd,start,plan,frames in strokes(meta,z):
        a,b = map(int,z['ticks'][k:k+2])
        first = int(a+np.flatnonzero(z['phase'][a:b]==2)[0])
        predicted = np.asarray(plan['predicted'][0])
        ctrl,track = Stop(),Tracker()
        onset = alarm = original = None
        requests = {}
        for (tick,pose,previous,t),e in zip(frames,meta['events'][k],strict=True):
            recorded = z['servo_delta'][index]
            requests[t] = recorded
            index += 1
            x = track.update(pose,start,cmd,predicted,tick)
            row = dict(forecast_mm=e['forecast_mm'],trim_mm=0.)
            ctrl.apply(pose,x,start,z['observed'][0],z['goal'],cmd,predicted,tick,previous,
                       recorded,row,{}, {},True)
            if live:
                for key in ('stop_alarm','stop_latched','stop_body','stop_peak_mm',
                            'stop_rate_mm_tick','stop_distance_mm'):
                    compare(row[key],e[key],key)
            if row['stop_latched'] and onset is None:
                onset = t
            if row['stop_alarm'] and alarm is None:
                alarm = t
            if e.get('shadow_brake') and original is None:
                original = t
        # Future strokes after a breach cannot prevent the first crossing.
        if breach is not None and breach<a:
            continue
        cross = breach if breach is not None and a<=breach<b else None
        lead = cross-onset if cross is not None and onset is not None else None
        path = reconstruct(cmd,first,requests,onset) if onset is not None else []
        before = [r for r in path if cross is not None and r[0]<cross]
        rows.append(dict(split=meta['split'],case=meta['case'],push=k+1,
                         alarm=alarm,latched=onset,first_breach=cross,lead_ticks=lead,
                         shadow_brake=original,max_cut_mm=max((r[4] for r in path),default=0.),
                         cut_before_breach_mm=max((r[4] for r in before),default=0.)))
    if index!=len(z['servo_ticks']):
        raise ValueError('Unassigned sample')
    return rows


def summarize(rows):
    violations = [r for r in rows if r['first_breach'] is not None]
    lead = [r['lead_ticks'] for r in violations if (r['lead_ticks'] or 0)>0]
    negative = [r for r in rows if r['first_breach'] is None]
    return dict(strokes=len(rows),first_breaches=len(violations),prior_latches=len(lead),
                at_least_8_ticks=sum(t>=8 for t in lead),
                median_lead_ms=float(np.median(lead)*1000./HZ) if lead else None,
                cut_before_breach_over_1mm=sum(r['cut_before_breach_mm']>=1. for r in violations),
                strokes_without_breach=len(negative),
                latched_without_breach=sum(r['latched'] is not None for r in negative),
                shadow_prior=sum(r['shadow_brake'] is not None and
                                 r['shadow_brake']<r['first_breach'] for r in violations))


def evaluate(folder,files,root=None):
    rows = []
    for log,z in records(folder,files,root):
        if root is not None:
            stem = root/'paired'/log['split']/f"full-{log['case']:03d}.npz"
            with np.load(stem,allow_pickle=False) as data:
                if 'brake_path' in data:
                    z['brake_path'] = data['brake_path']
            verify_path(z,log)
        rows.extend(diagnostics(log,z,live=root is not None))
    details = [r for r in rows if r['first_breach'] is not None or r['alarm'] is not None]
    return dict(counts=summarize(rows),events=details)


def run(publish=False,audit=False,root=None):
    files = dict(bridge=digest(WEIGHTS),filter=digest(FILTER))
    if audit:
        root = ROOT if root is None else root
        path = root/'scores/stops.json'
        result = dict(live=evaluate('pulse',files,root))
    else:
        if root is not None:
            raise ValueError('Fixed historical sources only')
        path = ROOT/'stop/alerts.json'
        result = {name:evaluate(name,files) for name in ('choice','evidence','carry')}
    for key,row in result.items():
        print(key,row['counts'])
    result.update(sources=files)
    if publish:
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        save(path,result)
    else:
        compare(result,read(path),'V169 brake replay')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--audit',action='store_true')
    cli.add_argument('root',type=Path,nargs='?')
    run(**vars(cli.parse_args()))
