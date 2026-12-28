"""Compose the four live V112 studio recordings and synchronized RGB-D feedback."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from pose_lab.audit import read
from rescue_lab.robot import FAMILIES
from rescue_render import ranking,source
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
    label(15,21,'V110    /    SUPPORT',SUB)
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
    msg = '8 extra review slots' if restore else 'Standard review'
    label(15,126,msg,tint,17)
    canvas.paste(c.resize((272,153),Image.Resampling.LANCZOS),(x,y))


def risk(warning):
    return f"V111  P(error > 30°)      {warning['tail_prob']:5.1%}"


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
        v = h['vector']
        body = ['YELLOW TARGET','RED NEIGHBOR','GREEN NEIGHBOR'][h['body']]
        rate = plan['requested_hz']
        setting = f'{rate:g} Hz set' if rate else 'At rest'
        title = f'{index+1:02d}   /   {body}   /   {setting}'
        retry = h.get('rescue')
        if index==1:
            admission(image,54,134,v)
        if retry:
            first = f"Retry     {retry['retained']} of {retry['proposed']} short pushes"
        elif index==1:
            first = 'Selected       '+('Learned stroke' if v['selected'] else 'Conventional stroke')
        else:
            first = f"Radius   {h['warning']['radius_deg']:5.1f}°   /   {h['warning']['source'].title()}"
        second = risk(h['warning'])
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
    if h.get('rescue'):
        return 'Drift check failed. Retry with a shorter push.'
    if v['cautious']:
        return f"Prior risk raised the candidate limit by 6 to {v['cap']}"
    if v['fallback']:
        return 'Low support added 8 review slots'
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
    retry = any(p.get('horizon',{}).get('rescue') for p in log['plans'])
    title = 'Can a shorter push recover the plan?' if retry else 'Choosing the next push with RGB-D'
    render(root,folder,split,version='V112',baseline='V46',inset=overlay,detail=detail,
           heading=title,preview_index=preview,
           group_label=split.upper()+(' LANE' if split in ('west','east') else ' FRICTION'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=FAMILIES)
    encode(**vars(cli.parse_args()))
