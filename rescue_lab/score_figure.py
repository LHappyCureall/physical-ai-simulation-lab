"""Inspect V112 decisions, short recovery pushes and actual planning latency."""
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
from .score_protocol import CONTROLS,changes,generation,intervention
from .score_report import block_report,check_reference,check_rollout

LEFT,RIGHT = cycle.LEFT,cycle.RIGHT
POLICIES = (('v46','V46',cycle.BLUE),('full','V112',GREEN))
NAMES = ('No recovery','No V110 update','No angular feedback','Fixed budget','V112 full')


def viewer(root,study):
    data = cycle.payload(root,study,bench=robot,version='V112')
    labels = dict(fallback='Expanded the pool after a low support estimate',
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
        for m,arm in zip(('v46','full'),item['pair'],strict=True):
            frames = arm['frames']
            for k,p in enumerate(row[m]['strokes'],1):
                frames[k]['detail'] += f" · Lateral error {p['transverse_mm']:+.2f} mm"
            event = row[m]['crossing']
            if event:
                frames[event['push']]['detail'] += f" · First breach at tick {event['tick']}"
        frames[0]['detail'] = (f"First difference ≥1 mm, ≥1 tick or a stop · {t['first_mm_or_tick'] or 'none'}"
                               f" · Generated second command executed · {'yes' if kind=='selected' else 'no'}")
        for s in r['searches']:
            batch = s['vector']
            if batch['uncertain']:
                tags.append('uncertain')
            if batch['cautious']:
                tags.append('cautious')
            detail = ''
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
    text = text.replace('rescued on push 5','passed on push 5')
    hidden = ['changed','world','library']+[k for k in ('early','high') if not counts[k]]
    text = re.sub('<option value="(?:'+'|'.join(hidden)+')">[^<]*</option>','',text)
    text = text.replace('Which prediction changed the move?', 'When did Franka try a shorter push?')
    text = text.replace('</footer>', ' Generation and scoring are separate. Removing one cost reranks '
                        'the already verified queues. Changing the generator requires a new execution.</footer>')
    path.write_text(text,encoding='utf8',newline='\n')


def recovery_figure(study,path):
    """One cell per layout, followed by search counts that include repeated attempts."""
    r = study['full']['recovery']
    family = list(study['cohorts'])
    groups = dict(primary=('#e1e7e5','No retry'),stop=('#607380','Never issued'),
                  miss=(cycle.BLUE,'Miss within limit'),breach=(RUST,'Drift breach'),pass_=(GREEN,'Joint pass'))
    fig = plt.figure(figsize=(16,8.4),facecolor=PAPER)
    try:
        previous.heading(fig,'What happened after the initial search found no safe push?',
            'Each numbered cell shows the first push that needed recovery. Color shows the final outcome on that layout.',
            'V109–V112    /    Recovery',version='V112')
        x0 = LEFT+.077
        w = (RIGHT-x0)/27
        for i in range(27):
            _label(fig,x0+(i+.5)*w,.697,f'{i:02d}',10.6,SOFT,align='center')
        for i,f in enumerate(family):
            _label(fig,LEFT,.633-.063*i,f.capitalize(),11.7,INK,True)
        counts = Counter()
        for c in study['cases']:
            row = c['full']
            retry = [s for s in row['searches'] if s.get('rescue')]
            if not retry:
                kind = 'primary'
            elif not any(s['queue_length'] for s in retry):
                kind = 'stop'
            else:
                kind = 'pass_' if row['success'] else 'breach' if row['peak_mm']>20. else 'miss'
            counts[kind] += 1
            x = x0+c['case']*w
            y = .633-family.index(c['split'])*.063
            fig.add_artist(Rectangle((x+.0015,y-.027),w-.003,.054,transform=fig.transFigure,
                                     linewidth=0,facecolor=groups[kind][0]))
            if retry:
                _label(fig,x+w/2,y,str(retry[0]['stroke']+1),12.,'white',True,align='center')
        for pos,(k,(color,title)) in zip([LEFT,.207,.392,.61,.797],groups.items(),strict=True):
            fig.add_artist(Rectangle((pos,.35),.012,.023,transform=fig.transFigure,linewidth=0,facecolor=color))
            _label(fig,pos+.019,.361,f'{title}   {counts[k]}',11.7,INK,True)
        _line(fig,LEFT,.302,RIGHT)
        data = [('Short contacts proposed',r['proposed']),('Retained for simulation',r['retained']),
                ('Short pushes issued',r['issued']),('Planner P95 on retries',f"{r['p95_ms']:.2f} ms" if r['calls'] else '—')]
        for i,(title,value) in enumerate(data):
            x = LEFT+i*.239
            _label(fig,x,.236,title,12.,SOFT)
            _label(fig,x,.162,str(value),21.,INK,True)
        _label(fig,LEFT,.067,'Recovery keeps the five-push budget. One layout can need several retries. Timing includes both searches and excludes arm motion.',11.5,SOFT)
        fig.savefig(path,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def render(root):
    trial,controls = [read(root/'scores'/f'{k}.json') for k in ('paired','ablate')]
    for block,study in [('paired',trial),('ablate',controls)]:
        block_report(block,study,Counter())
    forecast = read(root/'rollout.json')['paired']['full']
    if check_reference(trial,'full',forecast)!=check_rollout(trial,'full',forecast):
        raise ValueError('Unmatched V106 comparison')
    previous.main_figure(trial,controls,root/'franka.png',policies=POLICIES,modes=CONTROLS,names=NAMES,
                         fifth_label='Pass on 5',
                         title='How often did Franka place the target within the drift limit?',
                         population='108 paired layouts in four scene families.')
    recovery_figure(trial,root/'recovery.png')
    previous.forecast_figure(forecast['reference'],root/'rollout.png',version='V112',prior='V106',model='V111')
    viewer(root,trial)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    render(cli.parse_args().root)
