"""Encode the original V96 studio and RGB-D recordings of pair 000 in each family."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from pose_lab.audit import read
from lateral_lab.robot import FAMILIES
from lateral_render import lateral_info
from tools.passage_video import plan_map
from tools.refine_video import render
from tools.sequence_video import BG, INK, MINT, SUB, font


def overlay(image,z,plan,index,tick,done):
    plan_map(image,z,plan,index,tick,done)
    if done:
        return
    if index==0:
        title = '01   /   OPENING PROBE'
        first = 'One probe, four more pushes'
        second = 'Measure the target response'
    else:
        h = plan['horizon']
        f = h['finalists'][h['selected']]
        fees = h['lateral']['rows'][h['selected']]
        miss = 1000.*np.linalg.norm(np.asarray(f['path'][0][0][:2])-z['goal'])
        title = f'{index+1:02d}   /   '
        if index==1:
            title += 'SECOND PUSH'
            first = f'Predicted miss       {miss:6.2f} mm'
            second = 'Measure lateral drift next'
        else:
            title += 'SIDE CONTACT' if fees['side'] else 'VERIFIED CONTACT'
            first = f"V93 lateral forecast {fees['lateral_mm']:6.2f} mm"
            if fees['tail_prob'] is None:
                second = 'One feasible candidate'
            else:
                second = f"V95 Pr(error > 30°)  {fees['tail_prob']:6.1%}"
    draw = ImageDraw.Draw(image,'RGBA')
    draw.rounded_rectangle((54,503,439,638),11,fill=BG+'ef')
    draw.text((71,529),title,fill=MINT,font=font(17,1),anchor='lm')
    for y,line,color in ((566,first,SUB),(606,second,INK)):
        draw.text((71,y),line,fill=color,font=font(18,2),anchor='lm')


def detail(plan):
    if 'horizon' not in plan:
        return 'Measure motion and paddle impulse'
    h = plan['horizon']
    if h['lateral']['rows'][h['selected']]['side']:
        return 'V94 adds the selected side stroke'
    if h['lateral']['rows'][h['selected']]['lateral_mm'] is None:
        return 'Observe the target after push two'
    first = h['finalists'][h['lateral']['prior']]['commands'][0]
    if first!=plan['commands'][0]:
        return 'V96 changes the first command'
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
        interesting,side = [],[]
        for k,command in enumerate(z['actions']):
            p = log['plans'][k]
            np.testing.assert_array_equal(p['commands'][0],command)
            if k:
                before,after,_ = lateral_info(p)
                if after.get('side'):
                    side.append(k)
                if after['commands'][0]!=before['commands'][0]:
                    interesting.append(k)
        preview = (side or interesting or [min(2,len(z['actions'])-1)])[-1]
    render(root,folder,split,version='V96',baseline='V46',inset=overlay,detail=detail,
           heading='Can a side push bring the target back?',preview_index=preview,
           group_label=split.upper()+(' LANE' if split in ('west','east') else ' FRICTION'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=FAMILIES)
    encode(**vars(cli.parse_args()))
