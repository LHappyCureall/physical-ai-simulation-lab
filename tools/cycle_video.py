"""Encode uncut V72 pair 000 with the studio camera, RGB-D and the candidates considered."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from cycle_lab.robot import FAMILIES
from tools.clearance_video import overlay as base_overlay
from tools.passage_video import plan_map
from tools.refine_video import render
from tools.sequence_video import BG,INK,MINT,SUB,font


def overlay(image,z,plan,index,tick,done):
    if index==0 or done:
        return base_overlay(image,z,plan,index,tick,done)
    plan_map(image,z,plan,index,tick,done)
    draw = ImageDraw.Draw(image,'RGBA')
    draw.rounded_rectangle((54,503,439,638),11,fill=BG+'ef')
    h = plan['horizon']
    f = h['finalists'][h['selected']]
    if index>=3:
        engine = 'GPU' if h['gpu'] else 'CPU'
        title = f"0{index+1}   /   {engine} CONTACT SEARCH"
        lines = [f"New proposals    {h['generated']:6d}",f"Kept / tested    {h['kept']:3d} / {h['screened']}"]
    else:
        title = f"{index+1:02d}   /   TARGET FORECAST"
        miss = 1000*np.linalg.norm(np.asarray(f['path'][0][0][:2])-z['goal'])
        lines = [f"Yaw correction  {np.rad2deg(f['yaw_delta'][0]):+6.2f} deg",f"Next error      {miss:6.2f} mm"]
    draw.text((71,529),title,fill=MINT,font=font(17,1),anchor='lm')
    for y,text,color in zip((567,607),lines,(SUB,INK)):
        draw.text((71,y),text,fill=color,font=font(18,2),anchor='lm')


def detail(plan):
    if 'clearance' in plan:
        return ('Back off before lowering the paddle' if plan['clearance']['modified']
                else 'The original approach clears the 8 mm margin')
    h = plan['horizon']
    if h['generated']:
        f = h['finalists'][h['selected']]
        shift = np.asarray(f['path'][0][0][:2])-f['unrotated'][0][0][:2]
        return f"World model adjusts target XY by {1000*np.linalg.norm(shift):.2f} mm"
    return f"Predicted joint success   {100*h['finalists'][h['selected']]['reach']:.1f}%"


def encode(root,split):
    if split not in FAMILIES or any((root/f'{split}-pair.{s}').exists() for s in ('mp4','png')):
        raise ValueError('Use a fresh family output')
    folder = root/'paired'/split
    with np.load(folder/'full-000.npz',allow_pickle=False) as z:
        preview = min(3,len(z['actions'])-1)
    if preview<0:
        raise ValueError('No studio action')
    render(root,folder,split,version='V72',baseline='V46',inset=overlay,detail=detail,
           heading='Predicting the next contact',preview_index=preview,
           group_label=split.upper()+(' LANE' if split in ('west','east') else ' FRICTION'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=FAMILIES)
    encode(**vars(cli.parse_args()))
