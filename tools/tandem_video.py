"""Compose the four live V100 studio recordings and synchronized RGB-D feedback."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from pose_lab.audit import read
from tandem_lab.robot import FAMILIES
from tandem_render import ranking
from tools.passage_video import plan_map
from tools.refine_video import render
from tools.sequence_video import BG,INK,MINT,SUB,font


def risk(scores):
    if scores['world_skipped']:
        return 'V98 skipped    /    clear ranking'
    if scores['tail_prob'] is None:
        return 'Only one feasible candidate'
    return f"V98 Pr(error > 30°)        {scores['tail_prob']:5.1%}"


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
        row = h['tandem']['rows'][j]
        fees = dict(h['lateral']['rows'][j],world_skipped=h['tandem']['world_skipped'])
        body = ['YELLOW TARGET','RED NEIGHBOR','GREEN NEIGHBOR'][h['body']]
        title = f'{index+1:02d}   /   {body}'
        if index==1:
            _,x,y,d,_ = row['forecast']
            first = f'End forecast      {x:4.1f} × {y:4.1f} mm'
            second = f'Predicted peak    {d:4.1f} mm'
        else:
            first = f"Next lateral miss   {fees['lateral_mm']:5.2f} mm"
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
    j = h['selected']
    original = h['finalists'][h['lateral']['prior']]
    if original['body']!=h['body']:
        return 'V100 changes which body to push'
    if original['commands'][0]!=plan['commands'][0]:
        return 'V100 changes the first command'
    if h['tandem']['rows'][j]['forecast'] is not None:
        return 'End forecast is along × across'
    if h['lateral']['rows'][j]['side']:
        return 'The arm chooses a side contact'
    return 'First command unchanged after scoring'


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
        preview = min(1,len(z['actions'])-1)
    render(root,folder,split,version='V100',baseline='V46',inset=overlay,detail=detail,
           heading='Which object should move next?',preview_index=preview,
           group_label=split.upper()+(' LANE' if split in ('west','east') else ' FRICTION'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=FAMILIES)
    encode(**vars(cli.parse_args()))
