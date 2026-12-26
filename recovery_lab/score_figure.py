"""V88 paired outcomes, timing, risk and replay views from audited records only."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cycle_lab import score_figure as cycle
from pose_lab.audit import read
from stage_lab import score_figure as stage
from tools.pose_figure import GREEN, INK, PAPER, RULE, RUST, SOFT, _axes, _label, _line

from . import robot
from .score_protocol import CONTROLS, DESIGN, changes, stability, verify_cases
from .score_report import check, check_reference

POLICIES = (('v46','V46',cycle.BLUE),('full','V88',GREEN))
NAMES = ('No safety update','No world update','No learned costs','No recovery','V88 full')
VARIANTS = dict(nosafe='second-push cost', noworld='world update',
                nolearn='learned costs', norecover='recovery cost', v82='V82 substitution')


def verify(study,block):
    verify_cases(study,block)
    for mode in DESIGN[block][2]:
        check([r[mode] for r in study['cases']],study[mode])
    return study['cases']


def viewer(root,study):
    data = stage.payload(root,study,bench=robot,version='V88')
    for entry,case in zip(data['rows'],study['cases'],strict=True):
        for mode,side in zip(('v46','full'),entry['pair'],strict=True):
            row = case[mode]
            if row['second_probability'] is not None:
                side['frames'][2]['detail'] += (
                    f" · V85 estimate of drift breach {row['second_probability']:.1%}"
                    + (' (scored offline)' if mode=='v46' else ''))
            if row['crossing']:
                event = row['crossing']
                frame = side['frames'][event['push']]
                frame['detail'] += f" · First drift breach at tick {event['tick']} during {event['phase']}"
                if mode=='full' and event['push']==2:
                    entry['tags'].append('second')
            elif not row['success'] and row['status']=='planner stop' and mode=='full':
                entry['tags'].append('stopped')
        for s in case['full']['searches']:
            if not s['queue_length']:
                continue
            frame = entry['pair'][1]['frames'][s['stroke']+1]
            for key,label in [('safe','safe contact'),('recovery','recovery')]:
                if s[key+'_rays']:
                    frame['detail'] += f" · {s[key+'_rays']} {label} proposals"
                if s[key+'_selected']:
                    frame['detail'] += ' · Matched a '+label+' proposal'
                    entry['tags'].append(key)
            effect = changes(s)
            changed = [k for k in VARIANTS if effect[k]['command']]
            if changed:
                entry['tags'].extend(changed)
                frame['detail'] += ' · Different command when rescored ('+', '.join(VARIANTS[k] for k in changed)+')'
    labels = dict(second='V88 first exceeded 20 mm on push two',
                  stopped='V88 stopped early within drift limits and missed',
                  safe='V88 used a safety proposal',recovery='V88 used a recovery proposal')
    labels.update({k:'Different command with '+v if k=='v82' else 'Different command without '+v
                   for k,v in VARIANTS.items()})
    extra = ''.join(f'<option value="{key}">{label}</option>' for key,label in labels.items())
    stage.viewer(root,study,version='V88',data=data,extra=extra)


def main_figure(study,controls,output):
    rows = verify(study,'paired')
    verify(controls,'ablate')
    fig = plt.figure(figsize=(16,10.5),facecolor=PAPER)
    try:
        left,right = cycle.LEFT,cycle.RIGHT
        _label(fig,left,.949,'PHYSICAL AI SIMULATION LAB    /    V88',12,GREEN,True)
        _label(fig,right,.949,'Isaac Sim    •    Franka Panda    •    RGB-D',12,SOFT,align='right')
        _label(fig,left,.885,'Can early risk prediction and recovery improve placement?',25,bold=True)
        _label(fig,left,.832,'Four unseen shapes across 108 matched layouts. The target must finish within 10 mm. '
               'Both neighbors must stay within 20 mm throughout.',12,SOFT)
        _line(fig,left,.799,right,INK,1.2)
        cycle._outcomes(fig,rows,study,POLICIES,.5)
        cycle._families(fig,study,POLICIES)
        _line(fig,left,.444,right)
        cycle._controls(fig,controls,CONTROLS,NAMES)
        cycle._deadline(fig,rows,study,POLICIES,long_tail=True)
        _line(fig,left,.062,right)
        _label(fig,left,.032,'Dashed line at 50% success. Paired intervals resample layouts within each family.',10.3,SOFT)
        _label(fig,right,.032,'Timing includes probes and stops. Sensing and motion are separate.',10.3,SOFT,align='right')
        fig.savefig(output,dpi=150,facecolor=PAPER)
    finally:
        plt.close(fig)


def drift(study,output):
    """Compare first crossings with all terminal outcomes, including early stops."""
    fig = plt.figure(figsize=(15,7.5),facecolor=PAPER)
    try:
        left,right = .04,.96
        _label(fig,left,.94,'PHYSICAL AI SIMULATION LAB    /    V88',12,GREEN,True)
        _label(fig,right,.94,'108 paired layouts    •    240 Hz displacement traces',12,SOFT,align='right')
        _label(fig,left,.852,'Which push first moved a neighbor too far?',25,bold=True)
        _label(fig,left,.785,'A breach is irreversible. We count it once, even if the neighbor later moves back inside the 20 mm limit.',12,SOFT)
        _line(fig,left,.735,right,INK,1.1)
        _label(fig,left,.67,'First breach / layouts still at risk',15,bold=True)
        _label(fig,.566,.67,'All terminal outcomes',15,bold=True)
        ax = _axes(fig,[.06,.245,.45,.337])
        records = [study[key]['outcomes'] for key,_,_ in POLICIES]
        top = max([2]+[g['first'] for m in records for g in m['by_push']])
        for j,((_,name,color),data) in enumerate(zip(POLICIES,records,strict=True)):
            loc = np.arange(5)+.35*(j-.5)
            ax.bar(loc,[g['first'] for g in data['by_push']],.30,color=color)
            for pos,g in zip(loc,data['by_push'],strict=True):
                ax.text(pos,g['first']+.035*top,f"{g['first']}/{g['at_risk']}",va='bottom',ha='center',
                        weight='bold',color=color,fontsize=8.5)
            _label(fig,.865+j*.093,.605,name,11,color,True,align='right')
            _label(fig,.06+j*.096,.159,'■   '+name,12,color,True)
        ax.set(xlim=(-.55,4.55),ylim=(0.,top*1.29),xticks=range(5),
               xticklabels=['Probe','Push 2','Push 3','Push 4','Push 5'])
        items = [('pass','Joint pass'),('breach','Breach at any tick'),
                 ('clean_stop','Stopped early and missed'),('clean_budget','Missed after five pushes'),
                 ('tracking','Lost pose and missed')]
        for i,(key,name) in enumerate(items):
            y = .54-i*.069
            _line(fig,.566,y+.036,right,RULE)
            _label(fig,.566,y,name,12.,INK)
            for j,((_,_,color),data) in enumerate(zip(POLICIES,records,strict=True)):
                _label(fig,.865+j*.093,y,str(data['counts'][key]),13,color,True,align='right')
        _label(fig,.566,.159,'The last three rows stayed within the drift limit.',11,SOFT)
        _line(fig,left,.111,right)
        _label(fig,left,.061,'Bar height counts first breaches. The denominator counts layouts that executed that push without any earlier breach.',11.4,SOFT)
        fig.savefig(output,dpi=145,facecolor=PAPER)
    finally:
        plt.close(fig)


def ranking(study,forecast,output):
    """Same-pool command changes and errors on the same executed sequences."""
    check_reference(study,forecast)
    fig = plt.figure(figsize=(15,7.5),facecolor=PAPER)
    try:
        left,right = .04,.96
        _label(fig,left,.94,'PHYSICAL AI SIMULATION LAB    /    V88',12,GREEN,True)
        _label(fig,right,.94,'Fixed candidates    •    Frozen V82 comparison',12,SOFT,align='right')
        _label(fig,left,.852,'When did the model change the command?',25,bold=True)
        _label(fig,left,.785,'We swap one score or model at a time. The candidate set and physical feasibility checks stay fixed.',12,SOFT)
        _line(fig,left,.735,right,INK,1.1)
        data = study['full']['rerank']
        total = data['overall']['selected']
        _label(fig,left,.668,f'Command changes across {total} decisions',15,bold=True)
        axis = [.306,.365,.424,.483,.55]
        for x,name in zip(axis,['Push 2','3','4','5','Total']):
            _label(fig,x,.59,name,11,SOFT,align='right')
        interventions = [('nosafe','No second-push cost'),('norecover','No recovery cost'),
                         ('nolearn','No learned costs'),('noworld','No world update'),('v82','V82 in place of V86')]
        for i,(key,name) in enumerate(interventions):
            y = .525-i*.065
            _line(fig,left,y+.033,.55)
            _label(fig,left,y,name,12)
            for j,x in enumerate(axis):
                group = data['by_push'][str(j+2)] if j<4 else data['overall']
                number = group['changed'][key]['commands']
                _label(fig,x,y,str(number),12,GREEN if number else SOFT,j==4,align='right')
        _label(fig,left,.18,'Counts can overlap. Only the recorded action ran in this trial.',10.9,SOFT)
        x = .603
        _label(fig,x,.668,'Four-step rotation error',15,bold=True)
        coverage = stability(forecast)
        for loc,name in [(.82,'Windows'),(.893,'V82'),(.96,'V86')]:
            _label(fig,loc,.59,name,11,SOFT,align='right')
        for i,scene in enumerate((*robot.FAMILIES,'all')):
            items = [w['steps'][3] for case in forecast['cases'] if scene=='all' or case['split']==scene
                     for w in case['windows'] if len(w['steps'])==4]
            y = .525-i*.065
            _line(fig,x,y+.033,right)
            _label(fig,x,y,scene.capitalize(),12,bold=i==4)
            _label(fig,.82,y,str(len(items)),12,bold=i==4,align='right')
            for label,color,loc in [('reference',cycle.BLUE,.893),('after',GREEN,.96)]:
                value = np.mean([r['rotation_'+label+'_deg'] for r in items]) if items else None
                _label(fig,loc,y,f'{value:.2f}°' if items else '—',12,color,i==4,align='right')
        interval = coverage['pooled_ci95']
        if interval:
            _label(fig,x,.18,f"V86 mean, pooled 95% interval   {interval[0]:.2f}° – {interval[1]:.2f}°",10.9,SOFT)
        _line(fig,left,.111,right)
        _label(fig,left,.061,'The two models forecast the same four commands from one RGB-D observation. Layouts ending earlier cannot contribute a four-step error.',11.1,SOFT)
        fig.savefig(output,dpi=145,facecolor=PAPER)
    finally:
        plt.close(fig)


def render(root):
    main,control = [read(root/'scores'/f'{name}.json') for name in ('paired','ablate')]
    forecast = read(root/'rollout.json')['paired']['full']
    main_figure(main,control,root/'franka.png')
    viewer(root,main)
    cycle.rollout(forecast,root/'rollout.png',version='V88')
    drift(main,root/'drift.png')
    ranking(main,forecast,root/'ranking.png')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    render(cli.parse_args().root)
