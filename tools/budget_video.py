"""V60 live Isaac footage with synchronized planner, vision and physics records."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from budget_lab.robot import FAMILIES
from tools.passage_video import plan_map
from tools.refine_video import render
from tools.sequence_video import BG, INK, MINT, SUB, YELLOW, font


def overlay(image, z, p, index, tick, done):
    plan_map(image, z, p, index, tick, done)
    if done:
        return
    draw = ImageDraw.Draw(image,'RGBA')
    draw.rounded_rectangle((54,503,439,638),11,fill=BG+'ee')

    def label(y, text, color=INK, size=18, style=1):
        draw.text((71,y),text,fill=color,font=font(size,style),anchor='lm')

    h = p.get('horizon')
    if not h:
        label(529,'01   /   MATERIAL PROBE',MINT,17)
        label(567,'Measure the response to a push')
        label(607,'RGB-D  +  hand impulse',SUB)
        return
    r = h['finalists'][h['selected']]
    body = 'OBSTACLE' if h['body'] else 'TARGET'
    label(529,f'{body}    /    {5-index} LEFT BEFORE PUSH',YELLOW if h['body'] else MINT,16)
    label(567,f"Predicted return   {r['value']:+.3f}",INK,19,2)
    label(607,f"Shortfall cost     {1000*r['underpush_cost_m']:.2f} mm",SUB,18,2)


def detail(p):
    h = p.get('horizon')
    if not h:
        return 'Probe the material before planning'
    if h['learning']['joint']:
        return 'Check whether one more push can finish the task'
    if 'expanded_parents' in h:
        return 'Choose the last push from the latest RGB-D scan'
    return f"Compare {len(h['finalists'])} plans across five material hypotheses"


def encode(root, split):
    capture = root/'paired'/split
    with np.load(capture/'full-000.npz',allow_pickle=False) as z:
        chosen = min(3,len(z['actions'])-1)
    if chosen<0:
        raise ValueError('Empty trial')
    render(root,capture,split,version='V60',baseline='V46',inset=overlay,detail=detail,
           heading='Five pushes to reach the goal',preview_index=chosen,
           group_label=split.upper()+(' LANE' if split in ('west','east') else ' FRICTION'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('split',choices=FAMILIES)
    args = cli.parse_args()
    encode(args.root,args.split)
