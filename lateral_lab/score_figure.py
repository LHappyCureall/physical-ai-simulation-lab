"""Render V96 paired trials, lateral control and common-command forecasts."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from cycle_lab import score_figure as cycle
from pose_lab.audit import read
from tools.pose_figure import GREEN, INK, PAPER, RUST, SOFT, _axes, _label, _line
from . import robot
from .score_protocol import CONTROLS, changes, intervention
from .score_report import block_report, check_reference, check_rollout

LEFT,RIGHT,MID = cycle.LEFT,cycle.RIGHT,cycle.MID
POLICIES = (('v46','V46',cycle.BLUE),('full','V96',GREEN))
NAMES = ('No added contacts','No lateral cost','No spin cost','No return cost','V96 full')
COSTS = dict(nolateral='lateral',noworld='spin',nolearn='return')


def viewer(root,study):
    """Keep measured pair differences separate from fixed-state rescoring."""
    data = cycle.payload(root,study,bench=robot,version='V96')
    for entry,case in zip(data['rows'],study['cases'],strict=True):
        for (mode,_,_),side in zip(POLICIES,entry['pair'],strict=True):
            row = case[mode]
            frames = side['frames']
            frames[0].setdefault('detail','')
            for k,step in enumerate(row['strokes'],1):
                frames[k]['detail'] += f" · Lateral error {step['transverse_mm']:+.2f} mm"
            if mode=='full' and len(row['strokes'])>=2:
                second = row['strokes'][1]
                if second['cumulative_peak_mm']<=20. and abs(second['transverse_mm'])>10.:
                    entry['tags'].append('offset')
                    if row['success']:
                        entry['tags'].append('back')
                if len(row['strokes'])==5 and row['peak_mm']<=20. and row['abs_transverse_mm']>10.:
                    entry['tags'].append('lateral')
            if row['crossing']:
                event = row['crossing']
                frames[event['push']]['detail'] += f" · First breach at tick {event['tick']} during {event['phase']}"
                if mode=='full' and event['push']==2:
                    entry['tags'].append('second')
        order = intervention(case)
        split = order['first_mm_or_tick']
        direct = order['first_override']
        entry['tags'].append('diverged' if split else 'matched')
        if case['v46']['success']!=case['full']['success']:
            if direct is None:
                entry['tags'].append('unexplained')
            elif split and direct>split:
                entry['tags'].append('later')
        entry['pair'][1]['frames'][0]['detail'] = (
            f"First command difference ≥1 mm, ≥1 tick or a stop · {split or 'none'}"
            f" · First reranked or added command · {direct or 'none'}")
        for search in case['full']['searches']:
            if search['side_proposed']:
                entry['tags'].append('added')
            if not search['queue_length']:
                continue
            frame = frames[search['stroke']+1]
            fees = search['fees']
            if search['stroke']>=2:
                frame['detail'] += f" · Predicted absolute lateral error {fees['lateral_mm']:.2f} mm"
                frame['detail'] += f" · Extra proposals {search['side_proposed']}"
                if fees['radius_deg'] is not None:
                    frame['detail'] += f" · 90% radius {fees['radius_deg']:.1f}°"
                if fees['side']:
                    entry['tags'].append('side')
                    frame['detail'] += ' · Dispatched a V94 contact'
            picks = changes(search)
            if picks['base']['command']:
                entry['tags'].append('rerank')
                frame['detail'] += ' · V96 changed the top command in this pool'
            diff = [key for key in COSTS if picks[key]['command']]
            if diff:
                entry['tags'].extend(diff)
                frame['detail'] += ' · Sensitive to ' + ', '.join(COSTS[k] for k in diff) + ' cost'
    labels = dict(unexplained='Different outcomes, no direct override',
                  later='Different outcomes, override after divergence',
                  diverged='Commands differ by ≥1 mm, ≥1 tick or length',matched='All commands within 1 mm and 1 tick',
                  offset='V96 lateral error over 10 mm after push two without breach',
                  back='V96 recovered from that lateral error',
                  lateral='V96 lateral miss after five pushes within drift limit',
                  second='V96 first exceeded 20 mm on push two',
                  added='V96 proposed extra contacts',side='V96 issued an extra contact',
                  rerank='V96 reranked a command')
    labels.update({k:'Command changes without '+v+' cost' for k,v in COSTS.items()})
    counts = Counter(k for row in data['rows'] for k in set(row['tags']))
    extra = ''.join(f'<option value="{k}">{v} ({counts[k]})</option>' for k,v in labels.items() if counts[k])
    cycle.viewer(root,study,data=data,filters=extra)
    path = root/'inspect.html'
    text = path.read_text(encoding='utf8')
    # The common viewer includes three V72-specific filters.
    hidden = ['changed','world','library']+[k for k in ('early','high') if not counts[k]]
    text = re.sub('<option value="(?:'+'|'.join(hidden)+')">[^<]*</option>','',text)
    text = text.replace('Which prediction changed the move?', 'Did the correction bring the target back?')
    text = text.replace('</footer>', ' At reset the V96 card lists the first differing push '
                        'and the first reranked or added command. Lateral error is positive to the left of the reset-to-goal line. '
                        'Cost filters rescore one fixed pool at a time. '
                        'They do not replay the alternative command.</footer>')
    path.write_text(text,encoding='utf8',newline='\n')


def heading(fig,title,note,caption,*,version='V96'):
    _label(fig,LEFT,.945,'PHYSICAL AI SIMULATION LAB    /    '+version,12,GREEN,True)
    _label(fig,RIGHT,.945,caption,12,SOFT,align='right')
    _label(fig,LEFT,.862,title,24,bold=True)
    _label(fig,LEFT,.795,note,12,SOFT)
    _line(fig,LEFT,.755,RIGHT,INK,1.1)


def main_figure(study,controls,path,*,policies=POLICIES,modes=CONTROLS,names=NAMES,
                fifth_label='Rescued',target=.70,limit=100,
                title='Do lateral corrections help Franka reach the goal?',
                population='108 matched layouts across four unseen target shapes.'):
    rows = study['cases']
    fig = plt.figure(figsize=(16,10.5),facecolor=PAPER)
    try:
        _label(fig,LEFT,.95,'PHYSICAL AI SIMULATION LAB    /    '+policies[1][1],12,GREEN,True)
        _label(fig,RIGHT,.95,'Isaac Sim    •    Franka Panda    •    RGB-D',12,SOFT,align='right')
        _label(fig,LEFT,.89,title,25,bold=True)
        _label(fig,LEFT,.837,population+' '
               'Final target error ≤10 mm. Neither neighbor may move more than 20 mm at any tick.',12,SOFT)
        _line(fig,LEFT,.8,RIGHT,INK,1.2)
        cycle._outcomes(fig,rows,study,policies,target)
        cycle._families(fig,study,policies,fifth_label=fifth_label)
        _line(fig,LEFT,.444,RIGHT)
        cycle._controls(fig,controls,modes,names)
        cycle._deadline(fig,rows,study,policies,long_tail=True,limit=limit)
        if not study['full']['all_calls'][f'p95_under_{limit}_ms']:
            for label in fig.texts:
                if label.get_text()==f'P95 below {limit} ms':
                    label.set_text(f'Target missed · P95 ≥{limit} ms')
        _line(fig,LEFT,.064,RIGHT)
        _label(fig,LEFT,.033,'Paired intervals resample layouts within scene families. Timing excludes camera acquisition and arm motion.',11.,SOFT)
        fig.savefig(path,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def lateral_figure(study,path):
    """Show absolute cross-track errors and the extra contact decisions on one scale."""
    fig = plt.figure(figsize=(15,7.9),facecolor=PAPER)
    try:
        heading(fig,'Can the arm correct a sideways miss?',
                'Each point starts after push two, with neighbor drift still within 20 mm. '
                'Below the diagonal the target moved closer to its original goal line.',
                'V93–V94    /    Lateral control')
        data = {}
        for m,_,_ in POLICIES:
            items = []
            for r in study['cases']:
                row = r[m]
                if len(row['strokes'])<2 or row['strokes'][1]['cumulative_peak_mm']>20.:
                    continue
                used = any(s.get('fees',{}).get('side') for s in row['searches'])
                items.append((abs(row['strokes'][1]['transverse_mm']),row['abs_transverse_mm'],
                              row['success'],row['peak_mm']>20.,used))
            data[m] = items
        bound = max([30.]+[max(x,y) for pairs in data.values() for x,y,*_ in pairs])*1.06
        for x,(mode,title,color) in zip((LEFT,MID),POLICIES):
            rows = data[mode]
            q = study[mode]['lateral']
            _label(fig,x,.69,f"{title}    •    {len(rows)} layouts",15.,color,True)
            ax = _axes(fig,[x+.04,.286,.37,.35])
            ax.axhspan(0.,10.,color=GREEN,alpha=.06)
            ax.axvline(10.,ls='--',color=SOFT,lw=1.)
            ax.axhline(10.,ls='--',color=SOFT,lw=1.)
            ax.plot([0.,bound],[0.,bound],color=SOFT,lw=1.,alpha=.7)
            for a,b,ok,breach,side in rows:
                c = GREEN if ok else RUST if breach else cycle.BLUE
                ax.scatter(a,b,c=c,marker='D' if side else 'o',s=51 if side else 32,
                           linewidth=.8 if side else .45,edgecolor=INK if side else PAPER,zorder=3,alpha=.84)
            ax.set(xlim=(-1.,bound),ylim=(-1.,bound))
            _label(fig,x+.04,.65,'Final absolute lateral error (mm)',10.3,SOFT)
            _label(fig,x+.41,.228,'After push two (mm)',10.3,SOFT,align='right')
            _label(fig,x,.171,f"Over 10 mm after push two    {q['safe_off_line_after_two']}"
                   f"    •    Of these, passes    {q['recovered']}",11.5,bold=True)
        _line(fig,LEFT,.125,RIGHT)
        _label(fig,LEFT,.08,'●   Passed',11.4,GREEN,True)
        _label(fig,LEFT+.14,.08,'●   Missed within drift limit',11.4,cycle.BLUE,True)
        _label(fig,LEFT+.395,.08,'●   Drift breach',11.4,RUST,True)
        _label(fig,RIGHT,.08,'◆   V94 contact dispatched',11.4,INK,True,align='right')
        _label(fig,LEFT,.034,'A lateral error below 10 mm alone cannot establish success. The full target distance and the largest drift at any tick both count.',10.8,SOFT)
        fig.savefig(path,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def forecast_figure(study,path,*,version='V96',prior='V90',model='V95'):
    fig = plt.figure(figsize=(15,7.3),facecolor=PAPER)
    try:
        heading(fig,'How does orientation error grow over four pushes?',
                f'Mean target orientation error on SO(3). {prior} and {model} start with the same RGB-D observation '
                f'and replay the same {version} actions without new measurements.',
                model+'    /    Open-loop forecasts',version=version)
        groups = (('all','All available windows'),('four_steps','Only complete four-push sequences'))
        high = max([10.]+[r['rotation_deg'][k+'_ci95'][1] for g,_ in groups for r in study[g].values()
                         if r['windows'] for k in ('before','after')])
        for (group,label),x in zip(groups,(LEFT,MID)):
            data = [study[group][str(i)] for i in range(1,5)]
            _label(fig,x,.69,label,15.,bold=True)
            ax = _axes(fig,[x+.04,.256,.37,.37])
            ax.axhline(10.,ls='--',lw=1.25,color=RUST)
            for key,color,shift,symbol in [('before',cycle.BLUE,-.04,'o-'),('after',GREEN,.04,'s-')]:
                y = [r['rotation_deg'][key] if r['windows'] else np.nan for r in data]
                ci = [r['rotation_deg'][key+'_ci95'] if r['windows'] else [np.nan]*2 for r in data]
                positions = np.arange(1,5)+shift
                ax.vlines(positions,*np.array(ci).T,lw=2.7,color=color,alpha=.47)
                ax.plot(positions,y,symbol,color=color,lw=1.8,ms=6)
            counts = [f"{i} push{'es' if i>1 else ''}\nn = {r['windows']}" for i,r in enumerate(data,1)]
            ax.set(xlim=(.8,4.2),ylim=(0.,1.09*high),xticks=range(1,5),xticklabels=counts)
            ax.yaxis.set_major_formatter('{x:g}°')
        _line(fig,LEFT,.147,RIGHT)
        _label(fig,LEFT,.102,'●   '+prior,12.,cycle.BLUE,True)
        _label(fig,LEFT+.1,.102,'■   '+model,12.,GREEN,True)
        _label(fig,LEFT+.2,.102,'4-step target <10°',11.5,RUST,True)
        _label(fig,RIGHT,.102,'Whiskers show 95% bootstrap intervals from resampling layouts within each family.',11.3,SOFT,align='right')
        _label(fig,LEFT,.046,'Replay uses later commands recorded during closed-loop control. The original planner could revise its queue before each push.',11.,SOFT)
        fig.savefig(path,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def render(root):
    trial,controls = [read(root/'scores'/f'{k}.json') for k in ('paired','ablate')]
    for block,study in [('paired',trial),('ablate',controls)]:
        block_report(block,study,Counter())
    forecast = read(root/'rollout.json')['paired']['full']
    if check_reference(trial,'full',forecast)!=check_rollout(trial,'full',forecast):
        raise ValueError('Different reference windows')
    main_figure(trial,controls,root/'franka.png')
    lateral_figure(trial,root/'lateral.png')
    forecast_figure(forecast['reference'],root/'rollout.png')
    viewer(root,trial)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    render(cli.parse_args().root)
