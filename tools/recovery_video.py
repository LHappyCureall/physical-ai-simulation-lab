"""Compose the first live side-camera recording in each V88 family."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from recovery_lab.robot import FAMILIES
from tools.clearance_video import overlay as probe
from tools.passage_video import plan_map
from tools.refine_video import render
from tools.sequence_video import BG, INK, MINT, SUB, font


def overlay(image,z,plan,index,tick,done):
    if index==0 or done:
        return probe(image,z,plan,index,tick,done)
    plan_map(image,z,plan,index,tick,done)
    h = plan['horizon']
    f = h['finalists'][h['selected']]
    miss = 1000.*np.linalg.norm(np.asarray(f['path'][0][0][:2])-z['goal'])
    draw = ImageDraw.Draw(image,'RGBA')
    draw.rounded_rectangle((54,503,439,638),11,fill=BG+'ef')
    title = '02   /   NEIGHBOR RISK' if index==1 else f"{index+1:02d}   /   RECOVERY"
    first = f"Forecast error     {miss:6.2f} mm"
    second = (f"V85 risk score       {f['hazard']:.3f}" if index==1 else
              f"Next reach         {f['capacity_mm']:6.2f} mm" if h['backward'] else
              f"Descent gap        {f['clearance_mm']:6.2f} mm")
    draw.text((71,529),title,fill=MINT,font=font(17,1),anchor='lm')
    for y,line,color in ((566,first,SUB),(606,second,INK)):
        draw.text((71,y),line,fill=color,font=font(18,2),anchor='lm')


def detail(plan):
    if 'clearance' in plan:
        return ('Adjust the probe for 8 mm of clearance' if plan['clearance']['modified']
                else 'The approach clears the 8 mm margin')
    h = plan['horizon']
    if h['safe_rays']:
        return f"{h['safe_rays']} extra approaches    /    20 mm drift limit"
    return f"{h['recovery_rays']} recovery proposals    /    {h['kept']} plans kept"


def encode(root,split):
    if split not in FAMILIES or any((root/f'{split}-pair.{s}').exists() for s in ('mp4','png')):
        raise ValueError('Use a fresh family output')
    folder = root/'paired'/split
    with np.load(folder/'full-000.npz',allow_pickle=False) as z:
        preview = min(1,len(z['actions'])-1)
    if preview<0:
        raise ValueError('No studio action')
    render(root,folder,split,version='V88',baseline='V46',inset=overlay,detail=detail,
           heading='Will the next push exceed the drift limit?',preview_index=preview,
           group_label=split.upper()+(' LANE' if split in ('west','east') else ' FRICTION'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=FAMILIES)
    encode(**vars(cli.parse_args()))
