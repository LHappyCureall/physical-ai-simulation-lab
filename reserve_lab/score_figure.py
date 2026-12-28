"""Inspect V116 decisions, short recovery pushes and actual planning latency."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from cycle_lab import score_figure as cycle
from lateral_lab import score_figure as previous
from pose_lab.audit import read
from tools.pose_figure import GREEN,INK,PAPER,RUST,SOFT,_label,_line
from . import robot
from .score_protocol import BASELINE,CONTROLS,changes,generation,intervention,verify_cases
from .score_report import block_report,check_reference,check_rollout

LEFT,RIGHT = cycle.LEFT,cycle.RIGHT
POLICIES = (('v112','V112',cycle.BLUE),('full','V116',GREEN))
NAMES = ('No early search','No lift guard','No angular feedback','Fixed budget','V116 full')


def viewer(root,study):
    data = cycle.payload(root,study,bench=robot,version='V116',modes=BASELINE,verify=verify_cases,limit=80)
    labels = dict(expanded='Triggered early search on push three or four',
                  pose_lost='Stopped after losing a pose in either arm',
                  picked='Issued a proactive contact',
                  lift_change='Feedback changed the setpoint during lift',
                  lift_cross='First drift breach during lift',
                  lift_prior='V112 first breached during lift',
                  fallback='Expanded the pool after a low support estimate',
                  retried='Tried recovery after the primary search failed',
                  continued='Executed a recovery push',
                  saved='Joint pass after a recovery push',
                  stopped='No recovery action passed verification',
                  warned='High risk predicted for the chosen action',
                  cautious='Expanded the search after high angular risk',
                  selected='Executed a generated second push',
                  alternative='Feasible generated queue, standard command selected',
                  kept='Kept generated candidates, none on a feasible queue',
                  discarded='Screened out every generated contact',
                  moved='Executed a generated neighbor push',
                  changed_cost='Changed the second command by rescoring',
                  changed_angular='Different command without the angular cost',
                  uncertain='Raised the budget under uncertainty',
                  missed='Generated command selected, trial failed')
    for item,row in zip(data['rows'],study['cases'],strict=True):
        r,tags = row['full'],item['tags']
        kind = generation(r)
        tags.append(kind)
        if kind=='selected' and not r['success']:
            tags.append('missed')
        t = intervention(row)
        if t['changed_second']:
            tags.append('changed_cost')
        for m,arm in zip(('v112','full'),item['pair'],strict=True):
            frames = arm['frames']
            for k,p in enumerate(row[m]['strokes'],1):
                lifted = [f for f in row[m]['servo'] if f['stroke']==k-1 and f['lift']]
                frames[k]['detail'] += (f" · Push peak {p['through_push_mm']:.1f} mm"
                                        f" · Lift peak {p['lift_mm']:.1f} mm")
                if lifted:
                    n = sum(f['changed'] for f in lifted)
                    frames[k]['detail'] += f" · {n} changes in {len(lifted)} lift frames"
                    if n and m=='full':
                        tags.append('lift_change')
            if row[m]['status']=='lost pose':
                tags.append('pose_lost')
                frames[-1]['detail'] = (frames[-1].get('detail','')+
                    ' · Planner stopped after losing an RGB-D pose. The plot shows measured simulator state.')
            event = row[m]['crossing']
            if event:
                frames[event['push']]['detail'] += f" · First breach at tick {event['tick']} during {event['phase']}"
                if event['phase']=='lift':
                    tags.append('lift_cross' if m=='full' else 'lift_prior')
        frames[0]['detail'] = (f"First difference ≥1 mm, ≥1 tick or a stop · {t['first_mm_or_tick'] or 'none'}"
                               f" · Generated second command executed · {'yes' if kind=='selected' else 'no'}")
        for s in r['searches']:
            batch = s['vector']
            if batch['uncertain']:
                tags.append('uncertain')
            if batch['cautious']:
                tags.append('cautious')
            q = s['reserve']
            detail = ''
            if q['reach']:
                detail += (f" · Predicted error above tolerance {q['reach']['shortfall_mm']:.1f} mm"
                           f" · Urgency {q['reach']['urgency']:.1%}")
            if q['active']:
                tags.append('expanded')
                detail += f" · Kept {q['kept']} of {q['offered']} early contacts"
            if q['selected']:
                tags.append('picked')
                detail += ' · Proactive contact selected'
            if batch['support'] is not None:
                detail += f" · Support {batch['support']:.2%} · Cutoff {batch['cutoff']:.2%}"
                if batch['fallback']:
                    tags.append('fallback')
                    detail += ' · Low support raised the cap by eight'
            if batch['cautious']:
                detail += ' · Prior angular risk raised the cap by six'
            retry = s.get('rescue')
            if retry:
                tags.append('retried')
                tags.append('continued' if retry['success'] else 'stopped')
                if retry['success'] and r['success']:
                    tags.append('saved')
                detail += (f" · Primary search rejected all contacts · Recovery retained "
                           f"{retry['retained']} of {retry['proposed']} short pushes")
            if not s['queue_length']:
                frames[-1]['detail'] += detail + f" · Next search stopped after screening {batch['candidates']} candidates"
                continue
            a = s['angular']
            if a['radius_deg']>=20. or a['tail_prob']>=.15:
                tags.append('warned')
            detail += (f" · Chosen contact radius {a['radius_deg']:.1f}°"
                       f" · Risk of error above 30° {a['tail_prob']:.1%}")
            frame = frames[s['stroke']+1]
            frame['detail'] += detail + (f" · {batch['device'].upper()} screen kept {batch['retained']} of "
                               f"{batch['candidates']} · Cap {batch['cap']}")
            if s['stroke']==1:
                frame['detail'] += f" · Learned proposals retained {batch['kept']} of {batch['generated']}"
                if batch['selected']:
                    frame['detail'] += ' · Generated command executed'
                    if s['body']!=0:
                        tags.append('moved')
                frame['detail'] += f" · Forecast pass probability {s['fees']['forecast'][0]:.1%}"
            if changes(s)['noworld']['command']:
                tags.append('changed_angular')
                frame['detail'] += ' · Angular cost changed this command'
    counts = Counter(k for row in data['rows'] for k in set(row['tags']))
    extra = ''.join(f'<option value="{k}">{v} ({counts[k]})</option>' for k,v in labels.items() if counts[k])
    cycle.viewer(root,study,data=data,filters=extra)
    path = root/'inspect.html'
    text = path.read_text(encoding='utf8')
    text = text.replace('rescued on push 5','passed on push 5').replace('≥100 ms','≥80 ms')
    hidden = ['changed','world','library']+[k for k in ('early','high') if not counts[k]]
    text = re.sub('<option value="(?:'+'|'.join(hidden)+')">[^<]*</option>','',text)
    text = text.replace('Which prediction changed the move?', 'When did Franka change course?')
    text = text.replace('</footer>', ' Each peak measures drift from reset. Push peaks include approach and descent. '
                        'Lift frames show requested changes before motion smoothing.</footer>')
    path.write_text(text,encoding='utf8',newline='\n')


def recovery_figure(study,path):
    """One cell per reset. A row of raw counts keeps repeated decisions separate."""
    info = study['full']['early']
    family = list(study['cohorts'])
    groups = dict(regular=('#e1e7e5','No trigger'),other=('#79939f','Trigger only'),
                  miss=(cycle.BLUE,'Goal miss'),breach=(RUST,'Drift breach'),pass_=(GREEN,'Joint pass'))
    fig = plt.figure(figsize=(16,9.8),facecolor=PAPER)
    try:
        previous.heading(fig,'When did Franka act before the last push?',
            'Each cell is one V116 layout. The number marks the first proactive contact issued. '
            'Colored outcomes apply only to layouts with an issued contact.',
            'V113–V116    /    Contact choice and lift',version='V116')
        x0 = LEFT+.077
        w = (RIGHT-x0)/27
        for i in range(27):
            _label(fig,x0+(i+.5)*w,.705,f'{i:02d}',10.7,SOFT,align='center')
        for i,f in enumerate(family):
            _label(fig,LEFT,.652-.054*i,f.capitalize(),11.8,INK,True)
        counts = Counter()
        for c in study['cases']:
            row = c['full']
            calls = [s for s in row['searches'] if s['reserve']['active']]
            picked = [s for s in calls if s['reserve']['selected']]
            if not picked:
                kind = 'other' if calls else 'regular'
            else:
                kind = 'pass_' if row['success'] else 'breach' if row['peak_mm']>20. else 'miss'
            counts[kind] += 1
            x = x0+c['case']*w
            y = .652-family.index(c['split'])*.054
            fig.add_artist(Rectangle((x+.0015,y-.023),w-.003,.046,transform=fig.transFigure,
                                     linewidth=0,facecolor=groups[kind][0]))
            if picked:
                _label(fig,x+w/2,y,str(picked[0]['stroke']+1),12.,'white',True,align='center')
        for pos,(k,(color,title)) in zip([LEFT,.22,.42,.60,.80],groups.items(),strict=True):
            fig.add_artist(Rectangle((pos,.408),.012,.021,transform=fig.transFigure,linewidth=0,facecolor=color))
            _label(fig,pos+.019,.418,f'{title}   {counts[k]}',11.8,INK,True)
        _line(fig,LEFT,.37,RIGHT)
        _label(fig,LEFT,.317,'Proactive search',16,INK,True)
        _label(fig,.49,.317,'V116',12,GREEN,True,align='right')
        _label(fig,.55,.317,'First drift breach',16,INK,True)
        for x,(_,label,color) in zip((.85,RIGHT),POLICIES):
            _label(fig,x,.317,label,12,color,True,align='right')
        columns = [('Searches on pushes 3 and 4','calls'),('Extra contacts proposed','proposed'),
                   ('Kept for simulation','kept'),('Proactive pushes executed','issued')]
        phases = [('Approach or descent',('approach','descend')),('Push',('push',)),
                  ('Lift',('lift',)),('Park or settle',('park','settle'))]
        for j,((label,key),(title,events)) in enumerate(zip(columns,phases)):
            y = .26-.05*j
            _label(fig,LEFT,y,label,12.5,INK)
            _label(fig,.49,y,f"{info[key]:,}",13,GREEN,True,align='right')
            _label(fig,.55,y,title,12.5,INK)
            for x,(mode,_,color) in zip((.85,RIGHT),POLICIES):
                first = study[mode]['release']['first_breaches']
                value = sum(first.get(phase,0) for phase in events)
                _label(fig,x,y,str(value),13,color,True,align='right')
        _line(fig,LEFT,.075,RIGHT)
        _label(fig,LEFT,.038,'A layout can trigger several searches. A breach counts once, '
               'when either neighbor first passes 20 mm from its reset position.',11.5,SOFT)
        fig.savefig(path,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def render(root):
    trial,controls = [read(root/'scores'/f'{k}.json') for k in ('paired','ablate')]
    for block,study in [('paired',trial),('ablate',controls)]:
        block_report(block,study,Counter())
    forecast = read(root/'rollout.json')['paired']['full']
    if check_reference(trial,'full',forecast)!=check_rollout(trial,'full',forecast):
        raise ValueError('Unmatched V111 comparison')
    previous.main_figure(trial,controls,root/'franka.png',policies=POLICIES,modes=CONTROLS,names=NAMES,
                         fifth_label='Pass on 5',target=.75,limit=80,
                         title='Did Franka place more targets within the drift limit?',
                         population='108 paired layouts in four scene families.')
    recovery_figure(trial,root/'recovery.png')
    previous.forecast_figure(forecast['reference'],root/'rollout.png',version='V116',prior='V111',model='V115')
    viewer(root,trial)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    render(cli.parse_args().root)
