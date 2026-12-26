"""Render V92 paired trials, second-push risk and common-command forecasts."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from cycle_lab import score_figure as cycle
from pose_lab.audit import read
from tools.pose_figure import GREEN, INK, PAPER, RUST, SOFT, _axes, _label, _line
from . import robot
from .score_protocol import CONTROLS, changes, intervention
from .score_report import block_report, check_reference, check_rollout

LEFT,RIGHT,MID = cycle.LEFT,cycle.RIGHT,cycle.MID
POLICIES = (('v46','V46',cycle.BLUE),('full','V92',GREEN))
NAMES = ('No risk cost','No spin cost','No handoff','No return cost','No fallback','V92 full')
COSTS = dict(norisk='risk',noworld='spin',nohandoff='handoff',nolearn='return')


def viewer(root,study):
    """Keep measured pair differences separate from fixed-state rescoring."""
    data = cycle.payload(root,study,bench=robot,version='V92')
    for entry,case in zip(data['rows'],study['cases'],strict=True):
        for (mode,_,_),side in zip(POLICIES,entry['pair'],strict=True):
            row = case[mode]
            frames = side['frames']
            frames[0].setdefault('detail','')
            if row['second']:
                q = row['second']
                frames[2]['detail'] += (f" · V89 breach probability {q['breach']:.1%}"
                    + (' (offline)' if mode=='v46' else '')
                    + f" · Predicted peak {q['drift_mm']:.1f} mm, measured {q['actual']['peak_mm']:.1f} mm"
                    + (' · Object contact' if q['actual']['contact'] else ' · No object contact'))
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
            f" · First reranked command or issued fallback · {direct or 'none'}")
        for item in case['full']['fallback']:
            entry['tags'].append('fallback')
            frames[min(len(frames)-1,item['push'])]['detail'] += (
                f" · Fallback on push {item['push']} " + ('issued' if item['issued'] else 'stopped'))
        for search in case['full']['searches']:
            if not search['queue_length']:
                continue
            frame = frames[search['stroke']+1]
            picks = changes(search)
            if picks['base']['command']:
                entry['tags'].append('rerank')
                frame['detail'] += ' · V92 changed the top command in this pool'
            diff = [key for key in COSTS if picks[key]['command']]
            if diff:
                entry['tags'].extend(diff)
                frame['detail'] += ' · Sensitive to ' + ', '.join(COSTS[k] for k in diff) + ' cost'
    labels = dict(unexplained='Different outcomes, no direct override',
                  later='Different outcomes, override after divergence',
                  diverged='Commands differ by ≥1 mm, ≥1 tick or length',matched='All commands within 1 mm and 1 tick',
                  second='V92 first exceeded 20 mm on push two',fallback='V92 attempted a fallback',
                  rerank='V92 reranked a command')
    labels.update({k:'Command changes without '+v+' cost' for k,v in COSTS.items()})
    counts = Counter(k for row in data['rows'] for k in set(row['tags']))
    extra = ''.join(f'<option value="{k}">{v} ({counts[k]})</option>' for k,v in labels.items() if counts[k])
    cycle.viewer(root,study,data=data,filters=extra)
    path = root/'inspect.html'
    text = path.read_text(encoding='utf8')
    # The common viewer includes three V72-specific filters.
    hidden = ['changed','world','library']+[k for k in ('early','high') if not counts[k]]
    text = re.sub('<option value="(?:'+'|'.join(hidden)+')">[^<]*</option>','',text)
    text = text.replace('Which prediction changed the move?', 'Where did the two plans diverge?')
    text = text.replace('</footer>', ' At reset the V92 card lists the first differing push '
                        'and the first command changed by reranking or a fallback. '
                        'Cost filters rescore one fixed pool at a time. '
                        'They do not replay the alternative command.</footer>')
    path.write_text(text,encoding='utf8',newline='\n')


def heading(fig,title,note,caption):
    _label(fig,LEFT,.945,'PHYSICAL AI SIMULATION LAB    /    V92',12,GREEN,True)
    _label(fig,RIGHT,.945,caption,12,SOFT,align='right')
    _label(fig,LEFT,.862,title,24,bold=True)
    _label(fig,LEFT,.795,note,12,SOFT)
    _line(fig,LEFT,.755,RIGHT,INK,1.1)


def main_figure(study,controls,path):
    rows = study['cases']
    fig = plt.figure(figsize=(16,10.5),facecolor=PAPER)
    try:
        _label(fig,LEFT,.95,'PHYSICAL AI SIMULATION LAB    /    V92',12,GREEN,True)
        _label(fig,RIGHT,.95,'Isaac Sim    •    Franka Panda    •    RGB-D',12,SOFT,align='right')
        _label(fig,LEFT,.89,'Do smaller changes to the plan improve placement?',25,bold=True)
        _label(fig,LEFT,.837,'108 matched layouts across four unseen target shapes. '
               'Final target error ≤10 mm. Neither neighbor may move more than 20 mm at any tick.',12,SOFT)
        _line(fig,LEFT,.8,RIGHT,INK,1.2)
        cycle._outcomes(fig,rows,study,POLICIES,67/108)
        cycle._families(fig,study,POLICIES)
        _line(fig,LEFT,.444,RIGHT)
        _label(fig,LEFT,.398,'C    Ablations',16,bold=True)
        _label(fig,cycle.EDGE,.398,'12 separate matched layouts',11.6,SOFT,align='right')
        columns = (.238,.323,.408,.492)
        for x,name in zip(columns,('Passes','Breaches','Calls','P95 ms')):
            _label(fig,x,.35,name,11.2,SOFT,align='right')
        _line(fig,LEFT,.33,cycle.EDGE)
        for i,(mode,name) in enumerate(zip(CONTROLS,NAMES,strict=True)):
            y = .304-.04*i
            q = controls[mode]
            clock = q['all_calls']
            style = dict(bold=mode=='full',color=GREEN if mode=='full' else INK)
            if mode=='full':
                _line(fig,LEFT,y+.02,cycle.EDGE)
            _label(fig,LEFT,y,name,11.6,**style)
            values = (q['successes'],q['breaches'],clock['decisions'],f"{clock['p95_ms']:.2f}")
            for x,value in zip(columns,values):
                _label(fig,x,y,str(value),11.6,align='right',**style)
        cycle._deadline(fig,rows,study,POLICIES,long_tail=True)
        _line(fig,LEFT,.064,RIGHT)
        _label(fig,LEFT,.033,'P95 includes probes, searches, retries and stops. Planning time excludes camera acquisition and arm motion.',11.,SOFT)
        fig.savefig(path,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def risk_figure(study,path):
    fig = plt.figure(figsize=(15,7.4),facecolor=PAPER)
    try:
        heading(fig,'Can a warning distinguish contact from excess drift?',
                'Each point is one executed second push. Risk is on the horizontal axis and peak neighbor drift on the vertical. '
                'Guides mark 20% risk and 20 mm.','V89    /    Second-push risk')
        records = {m:[c[m]['second'] for c in study['cases'] if c[m]['second']] for m,_,_ in POLICIES}
        maximum = max([25.]+[q['actual']['peak_mm'] for rows in records.values() for q in rows])
        xmax = max([.4]+[q['breach'] for rows in records.values() for q in rows])
        for x,(mode,name,color) in zip((LEFT,MID),POLICIES):
            info = study[mode]['second_push']
            title = 'scored offline' if mode=='v46' else 'scored online'
            _label(fig,x,.696,f"{name}   •   {info['n']} pushes {title}",15.,color,True)
            ax = _axes(fig,[x+.039,.308,.37,.326])
            ax.axvline(.2,ls='--',color=SOFT,lw=1.2)
            ax.axhline(20.,ls='--',color=RUST,lw=1.2)
            for contact,marker,c in [(False,'o',cycle.BLUE),(True,'^',GREEN)]:
                data = [q for q in records[mode] if q['actual']['contact']==contact]
                ax.scatter([q['breach'] for q in data],[q['actual']['peak_mm'] for q in data],
                           marker=marker,s=42,alpha=.75,edgecolors=PAPER,lw=.6,c=c,zorder=3)
            ax.set(xlim=(-.02,1.05*xmax),ylim=(-2.,1.09*maximum))
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.,decimals=0))
            ax.yaxis.set_major_formatter('{x:g} mm')
            _label(fig,x,.193,f"{info['caught']} flagged breaches   •   {info['missed']} missed"
                   f"   •   {info['above_threshold']-info['caught']} false positives",11.6,bold=True)
            if info['n']:
                _label(fig,x,.14,f"Brier score    V85  {info['prior_brier']:.4f}    /    V89  {info['brier']:.4f}"
                       f"      •      Drift MAE  {info['drift_mae_mm']:.2f} mm",11.3,SOFT)
        _line(fig,LEFT,.094,RIGHT)
        _label(fig,LEFT,.051,'●   No object contact',11.5,cycle.BLUE,True)
        _label(fig,LEFT+.20,.051,'▲   Object contact',11.5,GREEN,True)
        _label(fig,RIGHT,.051,'The 20% cutoff is diagnostic. The online cost varies with risk and drift.',11.,SOFT,align='right')
        fig.savefig(path,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def forecast_figure(study,path):
    fig = plt.figure(figsize=(15,7.3),facecolor=PAPER)
    try:
        heading(fig,'How does orientation error grow over four pushes?',
                'Mean target orientation error on SO(3). V86 and V90 start with the same RGB-D observation '
                'and replay the same V92 actions without new measurements.','V90    /    Open-loop forecasts')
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
        _label(fig,LEFT,.102,'●   V86',12.,cycle.BLUE,True)
        _label(fig,LEFT+.1,.102,'■   V90',12.,GREEN,True)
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
    risk_figure(trial,root/'risk.png')
    forecast_figure(forecast['reference'],root/'rollout.png')
    viewer(root,trial)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    render(cli.parse_args().root)
