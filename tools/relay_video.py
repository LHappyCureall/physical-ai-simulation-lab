"""Encode the original V92 studio and RGB-D recordings of pair 000 in each family."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from pose_lab.audit import read
from relay_lab.robot import FAMILIES
from relay_render import relay_info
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
        fees = h['relay']['rows'][h['selected']]
        miss = 1000.*np.linalg.norm(np.asarray(f['path'][0][0][:2])-z['goal'])
        title = f'{index+1:02d}   /   '
        if h['relay']['rescued']:
            title += 'FALLBACK CONTACT'
        else:
            title += ('CONTACT AND DRIFT' if index==1 else
                      'PUSH FOUR TO FIVE' if index==3 else 'SELECTED PLAN')
        if index==1:
            first = f"Contact score        {100*fees['contact']:6.1f}%"
            second = f"Over 20 mm score     {100*fees['breach']:6.1f}%"
        else:
            first = f'Forecast error      {miss:6.2f} mm'
            second = (f"Next push cost     {1000*fees['handoff_m']:+7.3f} mm" if index==3 else
                      f"Return cost        {1000*fees['learn_m']:+7.3f} mm" if index==4 else
                      f"Rotation cost      {1000*fees['world_m']:+7.3f} mm")
    draw = ImageDraw.Draw(image,'RGBA')
    draw.rounded_rectangle((54,503,439,638),11,fill=BG+'ef')
    draw.text((71,529),title,fill=MINT,font=font(17,1),anchor='lm')
    for y,line,color in ((566,first,SUB),(606,second,INK)):
        draw.text((71,y),line,fill=color,font=font(18,2),anchor='lm')


def detail(plan):
    if 'horizon' not in plan:
        return 'Measure motion and paddle impulse'
    h = plan['horizon']
    if h['relay']['rescued']:
        return 'Second search after a rejected plan'
    first = h['finalists'][h['relay']['prior']]['commands'][0]
    if first!=plan['commands'][0]:
        return 'V92 changes the first command'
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
        interesting = []
        for k,command in enumerate(z['actions']):
            p = log['plans'][k]
            np.testing.assert_array_equal(p['commands'][0],command)
            if k:
                before,after,_ = relay_info(p)
                if 'fallback' in p or after['commands'][0]!=before['commands'][0]:
                    interesting.append(k)
        preview = interesting[-1] if interesting else min(1,len(z['actions'])-1)
    render(root,folder,split,version='V92',baseline='V46',inset=overlay,detail=detail,
           heading='When should the arm change its plan?',preview_index=preview,
           group_label=split.upper()+(' LANE' if split in ('west','east') else ' FRICTION'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=FAMILIES)
    encode(**vars(cli.parse_args()))
