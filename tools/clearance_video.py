"""Pair 000 in each V64 scene. Original studio, RGB-D feedback and live plans."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from clearance_lab.robot import FAMILIES
from tools.passage_video import plan_map
from tools.refine_video import render
from tools.sequence_video import BG, INK, MINT, SUB, font


def overlay(image, z, plan, index, tick, done):
    plan_map(image, z, plan, index, tick, done)
    if done:
        return
    draw = ImageDraw.Draw(image,'RGBA')
    draw.rounded_rectangle((54,503,439,638),11,fill=BG+'ef')

    def label(y, text, color=INK, size=18, style=1):
        draw.text((71,y),text,fill=color,font=font(size,style),anchor='lm')

    if index==0:
        guard = plan['clearance']
        label(529,'01   /   RGB-D APPROACH CHECK',MINT,17)
        label(567,f"Original gap    {guard['before_mm']:6.2f} mm",SUB,18,2)
        label(607,f"Selected gap    {guard['after_mm']:6.2f} mm",INK,18,2)
        return
    h = plan['horizon']
    r = h['finalists'][h['selected']]
    label(529,'TERMINAL SUCCESS ESTIMATE',MINT,16)
    label(567,f"Selected plan     {100*r['reach']:.1f}%",INK,19,2)
    label(607,f"Verified options  {sum(a['feasible'] for a in h['finalists'])} / {len(h['finalists'])}",SUB,18,2)


def detail(plan):
    if 'clearance' in plan:
        return ('Change the approach to clear the target' if plan['clearance']['modified']
                else 'The original approach clears the 8 mm margin')
    h = plan['horizon']
    if h['adaptive']:
        return f"Test {h['extra_rays']} extra contact rays from the latest scan"
    return 'Compare forecasts across five material hypotheses'


def encode(root,split):
    folder = root/'paired'/split
    with np.load(folder/'full-000.npz',allow_pickle=False) as z:
        chosen = min(3,len(z['actions'])-1)
    if chosen<0:
        raise ValueError('No camera action')
    render(root,folder,split,version='V64',baseline='V46',inset=overlay,detail=detail,
           heading='Finding room for a push',preview_index=chosen,
           group_label=split.upper()+(' LANE' if split in ('west','east') else ' FRICTION'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=FAMILIES)
    args = cli.parse_args()
    encode(args.root,args.split)
