"""V100 matched placements, local push-two decisions and causal angular forecasts."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

import matplotlib.pyplot as plt
from cycle_lab import score_figure as cycle
from lateral_lab import score_figure as previous
from pose_lab.audit import read
from tools.pose_figure import GREEN,INK,PAPER,RUST,SOFT,_axes,_label,_line
from . import robot
from .score_protocol import CONTROLS,changes,intervention
from .score_report import block_report,check_reference,check_rollout

LEFT,RIGHT = cycle.LEFT,cycle.RIGHT
POLICIES = (('v46','V46',cycle.BLUE),('full','V100',GREEN))
NAMES = ('No push-two costs','No joint costs','No spin cost','No new value cost','V100 full')
TERMS = dict(prior='all V100 costs',nojoint='joint costs',noworld='spin cost',nolearn='new value cost')


def viewer(root,study):
    """Label fixed-pool reversals separately from measured trajectory differences."""
    data = cycle.payload(root,study,bench=robot,version='V100')
    labels = dict(swap='Push two reranked on the same proposals',
                  body='Push two switched the contacted body',
                  shift='Second commands differ by ≥1 mm or ≥1 tick',
                  clear='V100 reached the disk but disturbed a neighbor',
                  skipped='V98 inference skipped by the 2 mm rule',
                  side='V100 used a V94 contact',
                  early_breach='V100 first exceeded 20 mm on push two')
    labels.update({k:'Command changes without '+v for k,v in TERMS.items()})
    for item,row in zip(data['rows'],study['cases'],strict=True):
        t = intervention(row)
        tags = item['tags']
        for label,key in [('swap','changed_second'),('body','changed_body'),('shift','distinct_second')]:
            if t[key]:
                tags.append(label)
        if row['full']['final_mm']<=10. and not row['full']['success']:
            tags.append('clear')
        for (mode,_,_),arm in zip(POLICIES,item['pair'],strict=True):
            r = row[mode]
            frames = arm['frames']
            for k,p in enumerate(r['strokes'],1):
                frames[k]['detail'] += f" · Signed lateral error {p['transverse_mm']:+.2f} mm"
            if r['crossing']:
                event = r['crossing']
                frames[event['push']]['detail'] += f" · First breach at tick {event['tick']} during {event['phase']}"
                if mode=='full' and event['push']==2:
                    tags.append('early_breach')
        frames[0]['detail'] = (f"First difference ≥1 mm, ≥1 tick or a stop · {t['first_mm_or_tick'] or 'none'}"
             f" · Second command changed on this pool · {'yes' if t['changed_second'] else 'no'}")
        for s in row['full']['searches']:
            if not s['queue_length']:
                continue
            frame = frames[s['stroke']+1]
            f = s['fees']
            if s['stroke']==1:
                prob,x,y,d,value = f['forecast']
                frame['detail'] += (f" · Forecast for the end of the trial · Pass {prob:.1%} · Absolute errors "
                                    f"{x:.1f} mm longitudinal and {y:.1f} mm lateral · Peak drift {d:.1f} mm")
            if f['side']:
                tags.append('side')
                frame['detail'] += ' · V94 contact'
            if f['world_skipped']:
                tags.append('skipped')
                frame['detail'] += ' · The cost gaps ruled out a spin-induced change'
            elif f['radius_deg'] is not None:
                frame['detail'] += f" · V98 radius {f['radius_deg']:.1f}° · Risk above 30° {f['tail_prob']:.1%}"
            shifts = changes(s)
            diff = [k for k in TERMS if shifts[k]['command']]
            if diff:
                tags.extend(diff)
                frame['detail'] += ' · Command changes on removal of ' + ', '.join(TERMS[k] for k in diff)
    counts = Counter(k for row in data['rows'] for k in set(row['tags']))
    extra = ''.join(f'<option value="{k}">{v} ({counts[k]})</option>' for k,v in labels.items() if counts[k])
    cycle.viewer(root,study,data=data,filters=extra)
    path = root/'inspect.html'
    text = path.read_text(encoding='utf8')
    hidden = ['changed','world','library']+[k for k in ('early','high') if not counts[k]]
    text = re.sub('<option value="(?:'+'|'.join(hidden)+')">[^<]*</option>','',text)
    text = text.replace('Which prediction changed the move?', 'Did the second push change the outcome?')
    text = text.replace('</footer>', ' A fixed-pool comparison reranks the same proposals. '
                        'The two executions use separate RGB-D observations. '
                        'Their commands may differ even when the local ranking stays the same.</footer>')
    path.write_text(text,encoding='utf8',newline='\n')


def joint_figure(study,path):
    """Show the full joint criterion, including safe path failures inside the disk."""
    fig = plt.figure(figsize=(16,8.4),facecolor=PAPER)
    try:
        previous.heading(fig,'Where did the targets stop?',
             'Each dot marks a final target center. The disk has a 10 mm radius. A pass also requires both neighbors to stay within 20 mm at every tick.',
             'V97–V100    /    Joint control',version='V100')
        for (mode,label,color),x in zip(POLICIES,(LEFT,.36)):
            rows = [r[mode] for r in study['cases']]
            stats = study[mode]['joint']
            _label(fig,x,.701,f"{label}    •    {study[mode]['successes']} / {len(rows)} passed",15.,color,True)
            ax = _axes(fig,[x+.027,.235,.233,.444])
            ax.set_aspect('equal')
            ax.add_patch(plt.Circle((0.,0.),10.,color=GREEN,alpha=.09,zorder=1))
            ax.add_patch(plt.Circle((0.,0.),10.,edgecolor=GREEN,fill=False,lw=1.15,zorder=2))
            outside = 0
            for r in rows:
                a,b = r['longitudinal_mm'],r['transverse_mm']
                if max(abs(a),abs(b))>25.:
                    outside += 1
                    continue
                c = GREEN if r['success'] else RUST if r['peak_mm']>20. else cycle.BLUE
                ax.scatter(a,b,color=c,alpha=.77,edgecolor=PAPER,lw=.5,s=37,zorder=3)
            ax.set(xlim=(-25.,25.),ylim=(-25.,25.),yticks=range(-20,21,10),xticks=range(-20,21,10))
            _label(fig,x,.155,f"{outside} outside view    •    {stats['goal_breaches']} in disk with a breach",11.1,SOFT)
        x = .676
        _label(fig,x,.69,'What changed at push two?',15.,INK,True)
        pairs = sum(min(len(r[m]['actions']) for m,_,_ in POLICIES)>=2 for r in study['cases'])
        _label(fig,x,.62,f'{pairs} pairs with a second push',11.8,SOFT)
        _line(fig,x,.59,RIGHT)
        data = study['paired']['v46_vs_full']['interventions']
        for y,(key,text) in zip((.54,.47,.40,.33),
            [('changed_second','New command on the same pool'),('changed_body','Different body on the same pool'),
             ('distinct_second','Different command in execution'),('both','Both command checks changed')]):
            _label(fig,x,y,text,11.8,INK)
            _label(fig,RIGHT,y,str(data[key]['layouts']),12.4,GREEN,True,align='right')
        _line(fig,x,.286,RIGHT)
        _label(fig,x,.238,'The same-pool check uses one observation.',11.2,SOFT)
        _label(fig,x,.196,'The execution check compares separate runs',11.2,SOFT)
        _label(fig,x,.154,'with a threshold of 1 mm or one physics tick.',11.2,SOFT)
        _line(fig,LEFT,.113,RIGHT)
        _label(fig,LEFT,.059,'●   Passed',11.5,GREEN,True)
        _label(fig,.146,.059,'●   Missed within drift limit',11.5,cycle.BLUE,True)
        _label(fig,.356,.059,'●   Drift breach',11.5,RUST,True)
        _label(fig,RIGHT,.059,'Both axes in mm. Longitudinal error runs horizontally and lateral error vertically.',11.,SOFT,align='right')
        fig.savefig(path,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def render(root):
    trial,controls = [read(root/'scores'/f'{k}.json') for k in ('paired','ablate')]
    for block,data in [('paired',trial),('ablate',controls)]:
        block_report(block,data,Counter())
    forecast = read(root/'rollout.json')['paired']['full']
    if check_reference(trial,'full',forecast)!=check_rollout(trial,'full',forecast):
        raise ValueError('Unmatched reference windows')
    previous.main_figure(trial,controls,root/'franka.png',policies=POLICIES,modes=CONTROLS,names=NAMES,
                         title='Does planning from push two improve joint success?')
    joint_figure(trial,root/'joint.png')
    previous.forecast_figure(forecast['reference'],root/'rollout.png',version='V100',prior='V95',model='V98')
    viewer(root,trial)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    render(cli.parse_args().root)
