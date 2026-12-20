"""Use the original, time-aligned V52 studio frames for pair 000 on both surfaces."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from tools.passage_video import plan_map
from tools.refine_video import render
from tools.sequence_video import BG,INK,MINT,SUB,YELLOW,EDGE,font


def overlay(image,z,p,index,tick,done):
    plan_map(image,z,p,index,tick,done)
    if done:
        return
    draw = ImageDraw.Draw(image,'RGBA')
    draw.rounded_rectangle((54,503,415,638),11,fill=BG+'ee')
    def label(x,y,text,color=INK,size=18,style=1):
        draw.text((x,y),text,fill=color,font=font(size,style),anchor='lm')
    h = p.get('horizon')
    if not h:
        label(71,527,'01   /   MATERIAL PROBE',MINT,17)
        label(71,567,'Measure the response to a push')
        label(71,608,'RGB-D  +  hand impulse',SUB)
        return
    if h['body']:
        label(71,527,'OBSTACLE MOVE',YELLOW,17)
        label(71,567,'Clear space for a target push')
        label(71,608,'Keep the physical contact forecast',SUB)
        return
    r = h['finalists'][h['selected']]
    label(71,525,'PREDICTED CONTACT ONSETS',MINT,16)
    for i,(name,v,c) in enumerate(zip(('0','1','2+'),r['event_p'],(SUB,YELLOW,MINT))):
        x = 71+i*111
        label(x,555,f'{name}   {v:.0%}',c,17,2)
        draw.rectangle((x,573,x+93,579),fill=EDGE)
        draw.rectangle((x,573,x+int(93*v),579),fill=c)
    dx,dy,yaw = r['correction']
    label(71,607,f'XY {np.hypot(dx,dy)*1000:.2f} mm    Yaw {np.degrees(yaw):+.2f}°',INK,18,2)


def detail(p):
    if 'horizon' not in p:
        return 'Estimate mass and friction from RGB-D and impulse'
    h = p['horizon']
    change = h['learning']
    if change['changed']:
        return 'Learned model selected a different first push'
    if change['reranked']:
        return 'Same first push, different continuation'
    return 'First push retained after model review'


def encode(root,split):
    capture = root/'paired'/split
    with np.load(capture/'full-000.npz',allow_pickle=False) as z:
        chosen = min(1,len(z['actions'])-1)
    if chosen<0:
        raise ValueError('Empty trial')
    render(root,capture,split,version='V52',baseline='V46',inset=overlay,detail=detail,
           heading='Contact predictions in closed-loop MPC',preview_index=chosen)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=('low','high'))
    args = cli.parse_args()
    encode(args.root,args.split)
