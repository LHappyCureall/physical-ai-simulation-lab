"""Inspect V104 decisions, proposal attrition and actual planning latency."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

import matplotlib.pyplot as plt

from cycle_lab import score_figure as cycle
from lateral_lab import score_figure as previous
from pose_lab.audit import read
from tools.pose_figure import GREEN,INK,PAPER,RUST,SOFT,_label,_line
from . import robot
from .score_protocol import CONTROLS,changes,generation,intervention
from .score_report import block_report,check_reference,check_rollout

LEFT,RIGHT = cycle.LEFT,cycle.RIGHT
POLICIES = (('v46','V46',cycle.BLUE),('full','V104',GREEN))
NAMES = ('No generated contacts','No direct gradient','No angular cost','Fixed budget','V104 full')


def viewer(root,study):
    data = cycle.payload(root,study,bench=robot,version='V104')
    labels = dict(selected='Executed a generated second push',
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
            if not s['queue_length']:
                frames[-1]['detail'] += f" · Next search stopped after screening {batch['candidates']} candidates"
                continue
            frame = frames[s['stroke']+1]
            frame['detail'] += (f" · {batch['device'].upper()} screen kept {batch['retained']} of "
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
    text = text.replace('Which prediction changed the move?', 'Which generated contacts reached Franka?')
    text = text.replace('</footer>', ' Generation and scoring are separate. Removing one cost reranks '
                        'the already verified queues. Changing the generator requires a new execution.</footer>')
    path.write_text(text,encoding='utf8',newline='\n')


def generator_figure(study,path):
    result = study['full']
    summary = result['screening']
    whole,stages = summary['all'],summary['by_push']
    second = stages['2']
    fig = plt.figure(figsize=(16,8.4),facecolor=PAPER)
    try:
        previous.heading(fig,'Which generated contacts reached Franka?',
            'The left panel counts layouts at push two. The right panel counts all post-probe searches, including rejected queues.',
            'V101–V104    /    Learned contacts',version='V104')
        _label(fig,LEFT,.69,'A    Selection at push two',16.,INK,True)
        x = .525
        _label(fig,x,.69,'B    Candidate limit and measured time',16.,INK,True)
        choices = [('Matched layouts',study['layouts']),('Generated a proposal',second['proposed_calls']),
                   ('Kept at least one',second['retained_calls']),('Feasible queue',second['feasible_calls']),
                   ('Franka executed it',second['selected']),('Joint pass after execution',second['passes'])]
        for i,(title,n) in enumerate(choices):
            y = .59-.067*i
            color = cycle.BLUE if i<4 else GREEN
            _label(fig,LEFT,y,title,11.8,INK)
            _line(fig,.228,y,.434,'#dfE6E3',11.)
            if n:
                _line(fig,.228,y,.228+.206*n/study['layouts'],color,11.)
            _label(fig,.474,y,str(n),12.,color,True,align='right')
        columns = [x,.63,.701,.767,.833,RIGHT]
        for row,items in enumerate([['Push','Calls','28','36','44','P95 ms']]+[
                [k,d['calls'],*(d['caps'].get(str(n),0) for n in (28,36,44)),
                 f"{result['work']['by_push'][k]['search']['p95_ms']:.2f}"] for k,d in stages.items()]):
            y = .59-.067*row
            for i,(pos,v) in enumerate(zip(columns,items)):
                c = SOFT if row==0 else RUST if i==5 and float(v)>=100 else INK
                _label(fig,pos,y,str(v),12.,c,not row,align='right' if i else 'left')
            _line(fig,x,y-.032,RIGHT)
        _label(fig,x,.25,'28, 36 and 44 are caps on the number of initial candidates kept.',11.,SOFT)
        _line(fig,LEFT,.195,RIGHT)
        _label(fig,LEFT,.145,f"Learned proposals kept    {second['kept']} / {second['generated']}",12.,GREEN,True)
        _label(fig,x,.145,f"GPU screening calls    {whole['cuda']} / {whole['calls']}",12.,GREEN,True)
        _label(fig,LEFT,.07,'One first command can start several verified queues. Joint success requires a final target error ≤10 mm and peak drift ≤20 mm for both neighbors.',11.,SOFT)
        fig.savefig(path,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def render(root):
    trial,controls = [read(root/'scores'/f'{k}.json') for k in ('paired','ablate')]
    for block,study in [('paired',trial),('ablate',controls)]:
        block_report(block,study,Counter())
    forecast = read(root/'rollout.json')['paired']['full']
    if check_reference(trial,'full',forecast)!=check_rollout(trial,'full',forecast):
        raise ValueError('Unmatched V98 comparison')
    previous.main_figure(trial,controls,root/'franka.png',policies=POLICIES,modes=CONTROLS,names=NAMES,
                         title='Does learning where to push improve joint success?',
                         population='108 paired layouts in four scene families.')
    generator_figure(trial,root/'generator.png')
    previous.forecast_figure(forecast['reference'],root/'rollout.png',version='V104',prior='V98',model='V102')
    viewer(root,trial)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    render(cli.parse_args().root)
