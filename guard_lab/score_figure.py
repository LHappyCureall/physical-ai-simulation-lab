"""Inspect V124 decisions, early drift and actual planning latency."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from cycle_lab import score_figure as cycle
from lateral_lab import score_figure as previous
from pose_lab.audit import read
from tools.pose_figure import GREEN,INK,PAPER,RUST,SOFT,_axes,_label,_line
from . import robot
from .score_protocol import BASELINE,CONTROLS,changed,changes,generation,intervention,verify_cases
from .score_report import block_report,check_reference,check_rollout

LEFT,RIGHT = cycle.LEFT,cycle.RIGHT
POLICIES = (('v120','V120',cycle.BLUE),('full','V124',GREEN))
NAMES = ('No early cost','No actor','V119 spin','Fixed budget','V124 full')


def viewer(root,study):
    data = cycle.payload(root,study,bench=robot,version='V124',modes=BASELINE,verify=verify_cases,limit=80)
    labels = dict(alarm='Early risk alarm on push 2 or 3',
                  brake='Additional braking after an early alarm',
                  faster='Early warning raised the RGB-D rate',
                  changed_early='Early fee changed the command',
                  changed_actor='Paired actor changed the command',
                  missed_early='Early breach without warning',
                  early_breach='First breach before push four',
                  joint='Searched two-contact finishes',
                  queued='Issued a push from a two-contact finish',
                  same_fifth='Executed the queued fifth command exactly',
                  term_changed='Different command without the return cost',
                  guard_changed='Different command without the tip cost',
                  tip_guard='Tilt warning score of 0.15 or more',
                  tip_event='V124 object tilt reached 45°',
                  tip_baseline='V120 object tilt reached 45°',
                  expanded='Triggered early search on push three or four',
                  pose_lost='Stopped after losing a pose in either arm',
                  picked='Issued a proactive contact',
                  lift_change='Feedback changed the setpoint during lift',
                  lift_cross='First drift breach during lift',
                  lift_prior='V120 first breached during lift',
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
        if r['crossing'] and r['crossing']['push']<=3:
            tags.append('early_breach')
        for m,arm in zip(('v120','full'),item['pair'],strict=True):
            frames = arm['frames']
            for k,p in enumerate(row[m]['strokes'],1):
                lifted = [f for f in row[m]['servo'] if f['stroke']==k-1 and f['lift']]
                frames[k]['detail'] += (f" · Push peak {p['through_push_mm']:.1f} mm"
                                        f" · Lift peak {p['lift_mm']:.1f} mm"
                                        f" · Max tilt {max(p['tilt_deg']):.1f}°")
                if lifted:
                    n = sum(f['changed'] for f in lifted)
                    frames[k]['detail'] += f" · {n} changes in {len(lifted)} lift frames"
                    if n and m=='full':
                        tags.append('lift_change')
            if row[m]['status']=='lost pose':
                tags.append('pose_lost')
                frames[-1]['detail'] = (frames[-1].get('detail','')+
                    ' · Planner stopped after losing an RGB-D pose. The plot shows measured simulator state.')
            first = row[m]['tip']['first']
            if first:
                tags.append('tip_event' if m=='full' else 'tip_baseline')
                body = ('target','neighbor 1','neighbor 2')[first['body']]
                frames[first['push']]['detail'] += (f" · First tilt ≥45° on {body} at tick {first['tick']} "
                                                    f"during {first['phase']}, XY drift {first['drift_mm']:.1f} mm")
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
            search = retry['primary'] if retry else s
            if search['terminal120']['joint']:
                tags.append('joint')
                pool = [f for f in search['review'] if f['depth']==2]
                detail += f" · Feasible two-contact plans {sum(f['feasible'] for f in pool)} of {len(pool)}"
                if s['queue_length']==2:
                    tags.append('queued')
                    detail += ' · Issued the first of two planned actions'
                    if len(r['actions'])==5:
                        if s['continuation']==r['actions'][4]:
                            tags.append('same_fifth')
                            detail += ' · Push five matched the queue exactly'
                        else:
                            detail += ' · Replanning changed the fifth command'
                    else:
                        detail += ' · No fifth action executed'
            if not s['queue_length']:
                frames[-1]['detail'] += detail + f" · Next search stopped after screening {batch['candidates']} candidates"
                continue
            winner = s['review'][s['selected_index']]
            if 'guard124' in s:
                q = s['guard124']
                a = winner['early124']
                actual = r['strokes'][s['stroke']]['peak_mm']
                detail += (f" · Breach risk {a['breach']:.1%} · Peak drift forecast {a['peak_mm']:.1f} mm"
                           f" vs measured {actual:.1f} mm · Early fee {1000*a['fee_m']:+.2f} mm")
                if a['alarm']:
                    tags.append('alarm')
                    detail += ' · Early alarm'
                    offsets = [f['brake_mm'] for f in r['servo']
                               if f['stroke']==s['stroke'] and f['brake_mm']>0.]
                    if offsets:
                        tags.append('brake')
                        detail += (f" · Additional retreat requested on {len(offsets)} "
                                   f"{'frame' if len(offsets)==1 else 'frames'}, up to {max(offsets):.2f} mm")
                    else:
                        detail += ' · No additional braking'
                elif actual>20.:
                    tags.append('missed_early')
                if q['faster']:
                    tags.append('faster')
                    detail += ' · Camera rate raised to 30 Hz'
                if q['without']['command']:
                    tags.append('changed_early')
                    detail += ' · Removing the early fee changes the command'
                if q['regression']['command']:
                    tags.append('changed_actor')
                    detail += ' · Removing the actor changes the command'
            prediction = winner['finish120']
            detail += f" · Tilt warning {prediction['tip']:.3f}"
            if prediction['tip']>=.15:
                tags.append('tip_guard')
            for key,tag,label in [('return_m','term_changed','return'),('tip_m','guard_changed','tilt')]:
                if changed(s,key):
                    tags.append(tag)
                    detail += f" · Removing the {label} cost would switch commands"
            if prediction['success'] is not None:
                detail += (f" · Predicted terminal pass {prediction['success']:.1%}"
                           f" · Excess miss {prediction['miss_mm']:.1f} mm"
                           f" · Expected return {prediction['return_value']:+.2f}")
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
    text = re.sub(r'<h1>.*?</h1>','<h1>When did Franka respond to early drift?</h1>',text,count=1)
    text = text.replace('Only V38 passed','Only V120 passed').replace('Only V46 passed','Only V124 passed')
    text = text.replace("['V38','V46']","['V120','V124']")
    text = text.replace('</style>','nav .line{min-width:0;max-width:100%} '
                        'select{min-width:0} article{overflow-wrap:anywhere}</style>')
    text = text.replace('</footer>', ' XY peaks measure drift from reset. Push peaks cover approach and descent.  '
                        'Lift frames count requested changes before smoothing. Tilt measures lean away from vertical. '
                        'Removing costs compares only the recorded feasible queues.</footer>')
    path.write_text(text,encoding='utf8',newline='\n')


def guard_figure(study,path):
    """Plot achieved drift only for the selected post-probe contacts."""
    info = study['full']['guard124']
    fig = plt.figure(figsize=(16,10.),facecolor=PAPER)
    try:
        previous.heading(fig,'Did Franka anticipate early neighbor motion?',
            'Each point is an executed V124 action. The x-axis shows predicted peak neighbor drift. '
            'The y-axis shows its measured peak at 240 Hz.',
            'V121–V124    /    Early contact',version='V124')
        rows = []
        for c in study['cases']:
            r = c['full']
            for s in r['searches']:
                if 'guard124' in s:
                    a = s['review'][s['selected_index']]['early124']
                    rows.append((s['stroke']+1,a['peak_mm'],r['strokes'][s['stroke']]['peak_mm'],a['alarm']))
        xmax = max([25.]+[x for _,x,_,_ in rows])*1.07
        ymax = max([25.]+[y for _,_,y,_ in rows])*1.09
        for push,x0 in zip((2,3),(LEFT,cycle.MID)):
            q = info['by_push'][str(push)]
            _label(fig,x0,.701,f"Push {push}    /    {q['issued']} commands",15.,INK,True)
            _label(fig,x0+.41,.701,f"{q['alarm_breaches']} of {q['breaches']} breaches flagged",
                   11.,RUST,True,align='right')
            ax = _axes(fig,[x0+.035,.374,.37,.255])
            ax.axhspan(20.,ymax,color=RUST,alpha=.07)
            ax.axhline(20.,ls='--',color=RUST,lw=1.3)
            ax.axvline(17.,ls='--',color=SOFT,lw=1.)
            ax.plot([0.,xmax],[0.,xmax],color=SOFT,alpha=.5,lw=1.)
            for alarm in (False,True):
                points = [(x,y) for k,x,y,a in rows if k==push and a==alarm]
                if points:
                    x,y = np.array(points).T
                    ax.scatter(x,y,c=RUST if alarm else cycle.BLUE,marker='D' if alarm else 'o',
                               s=42 if alarm else 33,lw=.65,edgecolor=PAPER,alpha=.84,zorder=3)
            ax.set(xlim=(-.75,xmax),ylim=(-1.,ymax))
            _label(fig,x0+.035,.652,'Measured peak (mm)',10.8,SOFT)
            _label(fig,x0+.405,.308,'Predicted peak (mm)',10.8,SOFT,align='right')
        _label(fig,LEFT,.306,'●   No alarm',11.,cycle.BLUE,True)
        _label(fig,cycle.MID,.306,'◆   Risk alarm',11.,RUST,True)
        _line(fig,LEFT,.27,RIGHT)
        _label(fig,LEFT,.227,'First breach by push',13.,INK,True)
        for k in range(1,6):
            _label(fig,.193+.054*k,.227,f'{k}',11.5,INK,True,align='center')
        for i,(mode,name,color) in enumerate(POLICIES):
            y = .174-.048*i
            _label(fig,LEFT,y,name,12.,color,True)
            for k in range(1,6):
                n = study[mode]['guard124']['first_by_push'][str(k)]
                _label(fig,.193+.054*k,y,str(n),12.,color,True,align='center')
        _label(fig,cycle.MID,.227,'Decisions on pushes two and three',13.,INK,True)
        for i,(title,key) in enumerate([('Alarms','alarms'),('Rate raised','faster'),
                                        ('Fee changed move','changed'),('Actor changed move','actor_changed')]):
            x = cycle.MID+.216*(i%2)
            y = .174-.048*(i//2)
            _label(fig,x,y,title,11.5,INK)
            _label(fig,x+.185,y,str(info[key]),12.,GREEN,True,align='right')
        _line(fig,LEFT,.085,RIGHT)
        _label(fig,LEFT,.045,'An alarm requires a forecast of at least 17 mm or 20% breach risk. '
               'The shaded band starts at 20 mm. Cost comparisons hold the feasible queues fixed.',11.,SOFT)
        fig.savefig(path,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def render(root):
    trial,controls = [read(root/'scores'/f'{k}.json') for k in ('paired','ablate')]
    for block,study in [('paired',trial),('ablate',controls)]:
        block_report(block,study,Counter())
    forecast = read(root/'rollout.json')['paired']['full']
    if check_reference(trial,'full',forecast)!=check_rollout(trial,'full',forecast):
        raise ValueError('Unmatched V119 comparison')
    previous.main_figure(trial,controls,root/'franka.png',policies=POLICIES,modes=CONTROLS,names=NAMES,
                         fifth_label='Pass on 5',target=.75,limit=80,
                         title='Did Franka place more targets within the drift limit?',
                         population='108 paired layouts in four scene families.')
    guard_figure(trial,root/'guard.png')
    previous.forecast_figure(forecast['reference'],root/'rollout.png',version='V124',prior='V119',model='V123')
    viewer(root,trial)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    render(cli.parse_args().root)
