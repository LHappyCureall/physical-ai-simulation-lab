"""Inspect V108 decisions, proposal admission and actual planning latency."""
from argparse import ArgumentParser
from collections import Counter
from math import floor
from pathlib import Path
import re

import matplotlib.pyplot as plt

from cycle_lab import score_figure as cycle
from lateral_lab import score_figure as previous
from pose_lab.audit import read
from tools.pose_figure import GREEN,INK,PAPER,RUST,SOFT,_axes,_label,_line
from . import robot
from .score_protocol import CONTROLS,changes,generation,intervention
from .score_report import block_report,check_reference,check_rollout

LEFT,RIGHT = cycle.LEFT,cycle.RIGHT
POLICIES = (('v46','V46',cycle.BLUE),('full','V108',GREEN))
NAMES = ('No fallback','No paired update','No angular feedback','Fixed budget','V108 full')


def viewer(root,study):
    data = cycle.payload(root,study,bench=robot,version='V108')
    labels = dict(fallback='Restored the full standard pool',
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
            if batch['uncertain'] and not batch['fallback']:
                tags.append('uncertain')
            if batch['cautious']:
                tags.append('cautious')
            detail = ''
            if batch['support'] is not None:
                detail += f" · Support {batch['support']:.2%} · Cutoff {batch['cutoff']:.2%}"
                if batch['fallback']:
                    detail += ' · Restored all standard contacts'
            if batch['cautious']:
                detail += ' · Prior angular risk raised the cap by six'
            if not s['queue_length']:
                frames[-1]['detail'] += detail + f" · Next search stopped after screening {batch['candidates']} candidates"
                continue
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
    hidden = ['changed','world','library']+[k for k in ('early','high') if not counts[k]]
    text = re.sub('<option value="(?:'+'|'.join(hidden)+')">[^<]*</option>','',text)
    text = text.replace('Which prediction changed the move?', 'When did Franka restore the standard contacts?')
    text = text.replace('</footer>', ' Generation and scoring are separate. Removing one cost reranks '
                        'the already verified queues. Changing the generator requires a new execution.</footer>')
    path.write_text(text,encoding='utf8',newline='\n')


def support_figure(study,path):
    """Count feasible learned queues only in searches where the planner admitted them."""
    decisions = [s for r in study['cases'] for s in r['full']['searches'] if s['stroke']==1]
    cutoff, = {s['vector']['cutoff'] for s in decisions}
    hist = Counter()
    for s in decisions:
        v = s['vector']
        group = 0 if v['fallback'] else 2 if any(f['generated'] and f['feasible'] for f in s['review']) else 1
        hist[group,floor((v['support']-cutoff)*20)] += 1
    fig = plt.figure(figsize=(16,8.2),facecolor=PAPER)
    try:
        previous.heading(fig,'When did Franka restore the standard contacts?',
            'Support estimates the chance that a feasible queue starts with a learned contact. Below the cutoff the planner keeps every standard contact.',
            'V105–V108    /    Second push',version='V108')
        _label(fig,LEFT,.69,'A    Estimated support at the second search',16.,INK,True)
        x = .53
        _label(fig,x,.69,'B    Outcomes on the same layouts',16.,INK,True)
        ax = _axes(fig,[LEFT+.025,.292,.385,.30])
        # Bin boundaries coincide with the precise admission threshold.
        bins = range(min(-4,min(i for _,i in hist)),max(4,1+max(i for _,i in hist)))
        centers = [100*cutoff+5*i+2.5 for i in bins]
        bottom = [0]*len(bins)
        groups = [('Fallback',cycle.BLUE),('None feasible',RUST),('Feasible',GREEN)]
        for j,(label,color) in enumerate(groups):
            heights = [hist[j,i] for i in bins]
            ax.bar(centers,heights,bottom=bottom,width=4.5,color=color)
            bottom = [s+h for s,h in zip(bottom,heights)]
            _label(fig,LEFT+.009+j*.125,.207,f'■   {label}  {sum(heights)}',11.,color,True)
        ax.axvline(100*cutoff,ls='--',lw=1.65,color=INK)
        ax.set(xticks=range(0,101,10),ylim=(0,max(bottom)*1.15))
        ax.set_xlim(max(0,centers[0]-3),min(100,centers[-1]+3))
        ax.xaxis.set_major_formatter('{x:g}%')
        _label(fig,LEFT+.016,.625,'Layouts',11.,SOFT)
        _label(fig,LEFT+.41,.625,f'Dashed line at {cutoff:.2%}',11.,SOFT,align='right')
        columns = [x,.741,.803,.867,RIGHT]
        rows = [['V108 decision','Starts','V46','V108','Drift']]
        counts = study['paired']['v46_vs_full']['generation']
        for key,title in (('fallback','Fallback'),('selected','Learned contact'),('alternative','Standard chosen'),
                          ('kept','None feasible'),('discarded','Screened out'),('none','None proposed'),
                          ('no_second','Stopped')):
            if key in counts:
                a = counts[key]
                rows.append([title,a['layouts'],a['v46'],a['full'],f"{a['v46_breaches']} / {a['full_breaches']}"])
        for j,row in enumerate(rows):
            y = .608-min(.062,.31/(len(rows)-1))*j
            for i,(pos,v) in enumerate(zip(columns,row)):
                _label(fig,pos,y,str(v),11.8,INK if j else SOFT,not j,align='right' if i else 'left')
            _line(fig,x,y-.025,RIGHT)
        _label(fig,x,.22,'V46 and V108 count joint passes. Drift shows breaches for V46 / V108.',10.9,SOFT)
        _line(fig,LEFT,.152,RIGHT)
        _label(fig,LEFT,.105,'Fallback excludes all learned proposals before detailed checks, so their feasibility remains unknown. Each layout appears once per panel.',11.5,SOFT)
        _label(fig,LEFT,.054,'The rows depend on V108 observations and decisions. They describe different groups of starts and cannot isolate the effect of fallback.',11.5,SOFT)
        fig.savefig(path,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def render(root):
    trial,controls = [read(root/'scores'/f'{k}.json') for k in ('paired','ablate')]
    for block,study in [('paired',trial),('ablate',controls)]:
        block_report(block,study,Counter())
    forecast = read(root/'rollout.json')['paired']['full']
    if check_reference(trial,'full',forecast)!=check_rollout(trial,'full',forecast):
        raise ValueError('Unmatched V102 comparison')
    previous.main_figure(trial,controls,root/'franka.png',policies=POLICIES,modes=CONTROLS,names=NAMES,
                         title='How often did Franka place the target within the drift limit?',
                         population='108 paired layouts in four scene families.')
    support_figure(trial,root/'support.png')
    previous.forecast_figure(forecast['reference'],root/'rollout.png',version='V108',prior='V102',model='V106')
    viewer(root,trial)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    render(cli.parse_args().root)
