"""Show V84 scene 000 from the original Isaac side camera with live predicted distances."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from bound_lab.robot import FAMILIES
from tools.clearance_video import overlay as probe
from tools.passage_video import plan_map
from tools.refine_video import render
from tools.sequence_video import BG, INK, MINT, SUB, font


def overlay(image, z, plan, index, tick, done):
    if index==0 or done:
        return probe(image, z, plan, index, tick, done)
    plan_map(image, z, plan, index, tick, done)
    h = plan['horizon']
    f = h['finalists'][h['selected']]
    miss = 1000*np.linalg.norm(np.asarray(f['path'][0][0][:2])-z['goal'])
    draw = ImageDraw.Draw(image,'RGBA')
    draw.rounded_rectangle((54,503,439,638),11,fill=BG+'ef')
    title = f"{index+1:02d}   /   TARGET FORECAST"
    first = f"After this push     {miss:6.2f} mm"
    second = (f"Est. finish error   {f['residual_mm']:6.2f} mm" if h['backward'] else
              f"Descent gap         {f['clearance_mm']:6.2f} mm")
    draw.text((71,529),title,fill=MINT,font=font(17,1),anchor='lm')
    for y,line,color in ((566,first,SUB),(606,second,INK)):
        draw.text((71,y),line,fill=color,font=font(18,2),anchor='lm')


def detail(plan):
    if 'clearance' in plan:
        return ('Adjust the probe for 8 mm of clearance' if plan['clearance']['modified']
                else 'The approach clears the 8 mm margin')
    h = plan['horizon']
    if h['backward']:
        f = h['finalists'][h['selected']]
        return f"Next reach  {f['capacity_mm']:.1f} mm    /    245 possible follow-ups"
    return f"{h['drive_rays']} proposals    /    {h['unsafe_removed']} starts filtered"


def encode(root,split):
    if split not in FAMILIES or any((root/f'{split}-pair.{s}').exists() for s in ('mp4','png')):
        raise ValueError('Use a fresh family output')
    folder = root/'paired'/split
    with np.load(folder/'full-000.npz',allow_pickle=False) as z:
        preview = min(3,len(z['actions'])-1)
    if preview<0:
        raise ValueError('No studio action')
    render(root,folder,split,version='V84',baseline='V46',inset=overlay,detail=detail,
           heading='How far can Franka push within the limit?',preview_index=preview,
           group_label=split.upper()+(' LANE' if split in ('west','east') else ' FRICTION'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=FAMILIES)
    encode(**vars(cli.parse_args()))
