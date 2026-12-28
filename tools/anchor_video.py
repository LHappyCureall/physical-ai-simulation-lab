"""Compose the four live V108 studio recordings and synchronized RGB-D feedback."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from pose_lab.audit import read
from anchor_lab.robot import FAMILIES
from anchor_render import ranking,source
from tools.passage_video import plan_map
from tools.refine_video import render
from tools.sequence_video import BG,INK,MINT,SUB,font


def admission(canvas,x,y,screen):
    """Show the cutoff, support estimate and actual decision on a fixed 0–1 scale."""
    p,cut = screen['support'],screen['cutoff']
    restore = screen['fallback']
    scale = 3
    c = Image.new('RGB',(272*scale,153*scale),BG)
    d = ImageDraw.Draw(c)
    def label(a,b,msg,color,size=15,anchor='lm'):
        d.text((a*scale,b*scale),msg,fill=color,font=font(size*scale,1),anchor=anchor)
    amber = '#ffbb72'
    tint = amber if restore else MINT
    label(15,21,'V105    /    SUPPORT',SUB)
    label(257,21,f'{p:.1%}',tint,17,'rm')
    def bar(a,b,lo,hi,fill):
        d.rectangle(tuple(round(i*scale) for i in (a,lo,b,hi)),fill=fill)
    bar(15,257,46,58,'#304253')
    bar(15,15+p*242,46,58,tint)
    marker = 15+cut*242
    bar(marker-1,marker+1,40,65,INK)
    label(15,82,'Cutoff',SUB)
    label(257,82,f'{cut:.1%}',INK,15,'rm')
    bar(15,257,101,102,'#304253')
    msg = ('Fallback' if restore else 'Learned stroke' if screen['selected'] else 'Conventional stroke')
    label(15,126,msg,tint,17)
    canvas.paste(c.resize((272,153),Image.Resampling.LANCZOS),(x,y))


def risk(scores):
    if scores['world_skipped']:
        return 'V106 skipped    /    clear ranking'
    if scores['tail_prob'] is None:
        return 'Only one feasible candidate'
    return f"V106 Pr(error > 30°)        {scores['tail_prob']:5.1%}"


def overlay(image,z,plan,index,tick,done):
    plan_map(image,z,plan,index,tick,done)
    if done:
        return
    if index==0:
        title = '01   /   OPENING PROBE'
        first = 'Measure motion and impulse'
        second = 'Four more pushes available'
    else:
        h = plan['horizon']
        j = h['selected']
        v = h['vector']
        fees = dict(h['lateral']['rows'][j],world_skipped=h['tandem']['world_skipped'])
        body = ['YELLOW TARGET','RED NEIGHBOR','GREEN NEIGHBOR'][h['body']]
        title = f'{index+1:02d}   /   {body}'
        if index==1:
            if v['fallback']:
                first = f"Learned strokes set aside   {v['generated']}"
                second = f"Conventional pool           {v['retained']}"
            else:
                first = f"Learned strokes kept     {v['kept']:2d} / {v['generated']}"
                second = 'Chosen stroke     '+('Learned' if v['selected'] else 'Conventional')
            admission(image,54,134,v)
        else:
            first = f"Strokes kept     {v['retained']} of {v['candidates']}"
            second = risk(fees)
    draw = ImageDraw.Draw(image,'RGBA')
    draw.rounded_rectangle((54,503,465,638),11,fill=BG+'ef')
    draw.text((71,529),title,fill=MINT,font=font(17,1),anchor='lm')
    for y,line,color in ((566,first,SUB),(606,second,INK)):
        draw.text((71,y),line,fill=color,font=font(18,2),anchor='lm')


def detail(plan):
    if 'horizon' not in plan:
        return 'Estimate friction and mass'
    h = plan['horizon']
    v = h['vector']
    if v['cautious']:
        return f"Prior risk raised the candidate limit by 6 to {v['cap']}"
    if v['fallback']:
        return 'All conventional candidates enter review'
    device = 'GPU' if v['device']=='cuda' else 'CPU'
    return f"{device} screen     {v['candidates']} strokes × {v['hypotheses']} variants     /     {v['retained']} kept"


def encode(root,split):
    if split not in FAMILIES or any((root/f'{split}-pair.{s}').exists() for s in ('mp4','png')):
        raise ValueError('Use a fresh family output')
    folder = root/'paired'/split
    if (folder/'complete.txt').read_text().strip()!='OK':
        raise ValueError('Incomplete family')
    log = read(folder/'full-000.json')
    with np.load(folder/'full-000.npz',allow_pickle=False) as z:
        if len(log['actions'])!=len(z['actions']) or not len(z['actions']):
            raise ValueError('Missing actions')
        for k,command in enumerate(z['actions']):
            plan = log['plans'][k]
            np.testing.assert_array_equal(plan['commands'][0],command)
            if k:
                ranking(plan)
                source(plan,k)
        preview = min(1,len(z['actions'])-1)
    render(root,folder,split,version='V108',baseline='V46',inset=overlay,detail=detail,
           heading='When does the arm fall back?',preview_index=preview,
           group_label=split.upper()+(' LANE' if split in ('west','east') else ' FRICTION'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=FAMILIES)
    encode(**vars(cli.parse_args()))
