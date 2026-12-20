"""V56 original side camera, RGB-D frames, measured physics and terminal screening."""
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
    draw.rounded_rectangle((54,503,439,638),11,fill=BG+'ee')

    def label(x,y,text,color=INK,size=18,style=1):
        draw.text((x,y),text,fill=color,font=font(size,style),anchor='lm')

    h = p.get('horizon')
    if not h or h['body']:
        label(71,527,'OBSTACLE MOVE' if h else '01   /   MATERIAL PROBE',YELLOW if h else MINT,17)
        label(71,567,'Make room for the target' if h else 'Measure the response to a push')
        label(71,608,'RGB-D  +  hand impulse',SUB)
        return
    r = h['finalists'][h['selected']]
    label(71,525,'CONTACT ONSETS   /   CLASS SCORES',MINT,16)
    for i,(name,v,c) in enumerate(zip(('0','1','2+'),r['event_p'],(SUB,YELLOW,MINT))):
        x = 71+i*118
        label(x,555,f'{name}   {v:.2f}',c,17,2)
        draw.rectangle((x,573,x+93,579),fill=EDGE)
        draw.rectangle((x,573,x+int(93*v),579),fill=c)
    if h['learning']['joint']:
        label(71,607,f"{h['predecessors']} staging points    /    {h['expanded_parents']} expanded",INK,18,2)
    else:
        label(71,607,f"Onset penalty    {1000*r['onset_cost_m']:.2f} mm",INK,18,2)


def detail(p):
    h = p.get('horizon')
    if not h:
        return 'Estimate mass and friction from RGB-D and impulse'
    if h['learning']['joint']:
        return f"Push 4 + 5    /    {sum(len(f['commands'])==2 for f in h['finalists'])} verified two-push plans"
    if 'expanded_parents' in h:
        return 'Final adjustment from the latest RGB-D scan'
    if h['learning']['changed']:
        return 'Learned model selected a different first push'
    return 'Physical forecast retained' if h['body'] else 'First push retained after model review'


def encode(root,split):
    capture = root/'paired'/split
    with np.load(capture/'full-000.npz',allow_pickle=False) as z:
        chosen = min(3,len(z['actions'])-1)
    if chosen<0:
        raise ValueError('Empty trial')
    render(root,capture,split,version='V56',baseline='V46',inset=overlay,detail=detail,
           heading='Planning the final two pushes',preview_index=chosen)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=('low','high'))
    args = cli.parse_args()
    encode(args.root,args.split)
