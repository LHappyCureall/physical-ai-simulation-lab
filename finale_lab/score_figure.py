"""Inspect V120 decisions, two-contact finishes and actual planning latency."""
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
from .score_protocol import BASELINE,CONTROLS,changed,changes,generation,intervention,verify_cases
from .score_report import block_report,check_reference,check_rollout

LEFT,RIGHT = cycle.LEFT,cycle.RIGHT
POLICIES = (('v116','V116',cycle.BLUE),('full','V120',GREEN))
NAMES = ('No return model','No tip guard','V115 spin','Fixed budget','V120 full')


def viewer(root,study):
    data = cycle.payload(root,study,bench=robot,version='V120',modes=BASELINE,verify=verify_cases,limit=80)
    labels = dict(joint='Searched two-contact finishes',
                  queued='Issued a push from a two-contact finish',
                  same_fifth='Executed the queued fifth command exactly',
                  term_changed='Different command without the return cost',
                  guard_changed='Different command without the tip cost',
                  tip_guard='Tilt warning score of 0.15 or more',
                  tip_event='V120 object tilt reached 45°',
                  tip_baseline='V116 object tilt reached 45°',
                  expanded='Triggered early search on push three or four',
                  pose_lost='Stopped after losing a pose in either arm',
                  picked='Issued a proactive contact',
                  lift_change='Feedback changed the setpoint during lift',
                  lift_cross='First drift breach during lift',
                  lift_prior='V116 first breached during lift',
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
        for m,arm in zip(('v116','full'),item['pair'],strict=True):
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
            prediction = s['review'][s['selected_index']]['finish120']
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
    text = text.replace('Which prediction changed the move?', 'When did Franka change course?')
    text = text.replace('</footer>', ' XY peaks measure drift from reset. Push peaks cover approach and descent.  '
                        'Lift frames count requested changes before smoothing. Tilt measures lean away from vertical. '
                        'Removing costs compares only the recorded feasible queues.</footer>')
    path.write_text(text,encoding='utf8',newline='\n')


def terminal_figure(study,path):
    """One cell per reset. A row of raw counts keeps repeated decisions separate."""
    info = study['full']['terminal120']
    family = list(study['cohorts'])
    groups = dict(regular=('#e1e7e5','No 4th search'),other=('#79939f','No pair started'),
                  miss=(cycle.BLUE,'Goal miss'),breach=(RUST,'Drift breach'),pass_=(GREEN,'Joint pass'))
    fig = plt.figure(figsize=(16,9.8),facecolor=PAPER)
    try:
        previous.heading(fig,'What happened to the two-contact plan?',
            'Each cell is a V120 layout. Numbered cells show outcomes for two-contact plans started on push four. '
            'The number is the total pushes executed.',
            'V117–V120    /    Terminal planning and tilt',version='V120')
        x0 = LEFT+.077
        w = (RIGHT-x0)/27
        for i in range(27):
            _label(fig,x0+(i+.5)*w,.705,f'{i:02d}',10.7,SOFT,align='center')
        for i,f in enumerate(family):
            _label(fig,LEFT,.652-.054*i,f.capitalize(),11.8,INK,True)
        counts = Counter()
        for c in study['cases']:
            row = c['full']
            calls = [s for s in row['searches'] if s['stroke']==3]
            picked = [s for s in calls if s['queue_length']==2]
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
                _label(fig,x+w/2,y,str(len(row['actions'])),12.,'white',True,align='center')
        for pos,(k,(color,title)) in zip([LEFT,.22,.42,.60,.80],groups.items(),strict=True):
            fig.add_artist(Rectangle((pos,.408),.012,.021,transform=fig.transFigure,linewidth=0,facecolor=color))
            _label(fig,pos+.019,.418,f'{title}   {counts[k]}',11.8,INK,True)
        _line(fig,LEFT,.37,RIGHT)
        _label(fig,LEFT,.317,'Two-contact search',16,INK,True)
        _label(fig,.49,.317,'V120',12,GREEN,True,align='right')
        _label(fig,.55,.317,'Tilt diagnostics',16,INK,True)
        for x,(_,label,color) in zip((.85,RIGHT),POLICIES):
            _label(fig,x,.317,label,12,color,True,align='right')
        columns = [('Fourth-push searches','joint_calls'),('Two-contact queues checked','paired_queues'),
                   ('Two-contact queues feasible','paired_feasible'),('Queued fifth pushes executed exactly','joint_followed')]
        diagnostics = [('Peak tilt of any body','max_peak_deg'),('Layouts reaching 45°','tilted'),
                       ('Still tilted ≥45° at finish','tilted_at_end'),('Pose tracking stops','pose_stops')]
        for j,((label,key),(title,metric)) in enumerate(zip(columns,diagnostics,strict=True)):
            y = .26-.05*j
            _label(fig,LEFT,y,label,12.5,INK)
            _label(fig,.49,y,f"{info[key]:,}",13,GREEN,True,align='right')
            _label(fig,.55,y,title,12.5,INK)
            for x,(mode,_,color) in zip((.85,RIGHT),POLICIES):
                xval = study[mode]['tip'][metric]
                value = f'{xval:.1f}°' if metric=='max_peak_deg' else xval
                _label(fig,x,y,str(value),13,color,True,align='right')
        _line(fig,LEFT,.075,RIGHT)
        _label(fig,LEFT,.038,'Checks count queues. Each layout counts once for tilt. A drift breach takes priority over a goal miss. '
               'Tilt is a separate diagnostic.',11.5,SOFT)
        fig.savefig(path,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def render(root):
    trial,controls = [read(root/'scores'/f'{k}.json') for k in ('paired','ablate')]
    for block,study in [('paired',trial),('ablate',controls)]:
        block_report(block,study,Counter())
    forecast = read(root/'rollout.json')['paired']['full']
    if check_reference(trial,'full',forecast)!=check_rollout(trial,'full',forecast):
        raise ValueError('Unmatched V115 comparison')
    previous.main_figure(trial,controls,root/'franka.png',policies=POLICIES,modes=CONTROLS,names=NAMES,
                         fifth_label='Pass on 5',target=.75,limit=80,
                         title='Did Franka place more targets within the drift limit?',
                         population='108 paired layouts in four scene families.')
    terminal_figure(trial,root/'terminal.png')
    previous.forecast_figure(forecast['reference'],root/'rollout.png',version='V120',prior='V115',model='V119')
    viewer(root,trial)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    render(cli.parse_args().root)
