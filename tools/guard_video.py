"""Compose the four live V124 studio recordings and synchronized RGB-D feedback."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from pose_lab.audit import read
from guard_lab.robot import FAMILIES
from guard_render import ranking,source
from tools.passage_video import plan_map
from tools.refine_video import render
from tools.reserve_video import early_card
from tools.sequence_video import BG,INK,MINT,SUB,font


def finish_card(canvas,x,y,forecast,depth):
    """Separate the two-stroke plan from the first command actually executed."""
    tile = Image.new('RGB',(288,166),BG)
    d = ImageDraw.Draw(tile)
    def label(x,y,msg,tint=INK,size=16,anchor='lm'):
        d.text((x,y),msg,font=font(size,1),fill=tint,anchor=anchor)
    title = 'TWO-PUSH QUEUE' if depth==2 else 'ONE-PUSH QUEUE'
    label(15,21,'V124   /   '+title,SUB,15)
    d.line((15,40,273,40),fill='#304253')
    label(15,63,'Pass estimate',SUB)
    label(273,63,f"{forecast['success']:.1%}",MINT,18,'rm')
    label(15,101,'Goal excess',SUB)
    label(273,101,f"{forecast['miss_mm']:.1f} mm",INK,18,'rm')
    label(15,139,'Tilt score',SUB)
    color = '#ffbb72' if forecast['tip']>=.15 else INK
    label(273,139,f"{forecast['tip']:.3f}",color,18,'rm')
    canvas.paste(tile,(x,y))


def contact_card(canvas,x,y,score):
    """Pre-command predictions from the winning V124 contact."""
    tile = Image.new('RGB',(288,166),BG)
    draw = ImageDraw.Draw(tile)
    draw.text((15,21),'V124   /   EARLY CONTACT',font=font(15,1),fill=SUB,anchor='lm')
    draw.line((15,40,273,40),fill='#304253')
    for row,name,value in ((63,'Breach risk',f"{score['breach']:.1%}"),
                           (101,'Peak forecast',f"{score['peak_mm']:.1f} mm"),
                           (139,'Return',f"{score['return_value']:+.2f}")):
        color = '#ffbb72' if row<120 and score['alarm'] else MINT
        draw.text((15,row),name,font=font(16,1),fill=SUB,anchor='lm')
        draw.text((273,row),value,font=font(18,1),fill=color,anchor='rm')
    canvas.paste(tile,(x,y))


def risk(warning):
    return f"V123  P(error > 30°)      {warning['tail_prob']:5.1%}"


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
        v = h['vector']
        body = ['YELLOW TARGET','RED NEIGHBOR','GREEN NEIGHBOR'][h['body']]
        rate = plan['requested_hz']
        setting = f'{rate:g} Hz set' if rate else 'At rest'
        title = f'{index+1:02d}   /   {body}   /   {setting}'
        retry = h.get('rescue')
        q = h['reserve']
        selected = h['finalists'][h['selected']]
        score = selected['finish120']
        if 'early124' in selected:
            contact_card(image,54,134,selected['early124'])
        elif h['terminal120']['value']:
            finish_card(image,54,134,score,len(plan['commands']))
        elif q['reach'] is not None:
            early_card(image,54,134,q)
        if tick<len(z['phase']) and z['phase'][tick]==3:
            first = 'Lift guard   /   Limit outward drift'
        elif retry:
            first = f"Retry     {retry['retained']} of {retry['proposed']} short pushes"
        elif 'early124' in selected:
            first = f"Contact cost     {1000.*selected['early124']['fee_m']:+.2f} mm"
        elif h['terminal120']['joint']:
            first = f"Fourth push   /   {h['terminal120']['child_count']} follow-ups"
        elif score['tip']>=.15:
            first = f"Tilt score    {score['tip']:.3f}   /   Faster imaging"
        elif index==1:
            first = 'Selected       '+('Learned stroke' if v['selected'] else 'Conventional stroke')
        else:
            first = f"Radius   {h['warning']['radius_deg']:5.1f}°   /   {h['warning']['source'].title()}"
        second = risk(h['warning'])
    draw = ImageDraw.Draw(image,'RGBA')
    draw.rounded_rectangle((54,503,465,638),11,fill=BG+'ef')
    draw.text((71,529),title,fill=MINT,font=font(17,1),anchor='lm')
    for y,line,color in ((566,first,SUB),(606,second,INK)):
        draw.text((71,y),line,fill=color,font=font(18,2),anchor='lm')


def detail(plan):
    if 'horizon' not in plan:
        return 'Estimate friction and mass'
    h = plan['horizon']
    v = h['vector']
    if h.get('rescue'):
        return 'Drift check failed. Retry with a shorter push.'
    winner = h['finalists'][h['selected']]
    if 'early124' in winner:
        score = winner['early124']
        return f"Safety screen    /    Actor preference {score['advantage']:+.2f}"
    selected = winner['finish120']
    if h['terminal120']['joint']:
        return ('Recheck push five after moving' if len(plan['commands'])==2
                else 'Joint search selected one stroke')
    if h['terminal120']['value']:
        return f"Last push   /   Expected goal excess {selected['miss_mm']:.1f} mm"
    if selected['tip']>=.15:
        return f"Tilt score {selected['tip']:.3f}   /   Requested feedback at 30 Hz"
    r = h['reserve']
    if r['active']:
        return f"Early search     {r['kept']} of {r['offered']} new proposals kept"
    if v['cautious']:
        return f"Prior risk raised the candidate limit by 6 to {v['cap']}"
    if v['fallback']:
        return 'Low support added 8 review slots'
    device = 'GPU' if v['device']=='cuda' else 'CPU'
    return f"{device} screen     {v['candidates']} strokes × {v['hypotheses']} variants     /     {v['retained']} kept"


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
                source(plan,k)
        preview = min(1,len(z['actions'])-1)
    title = 'Choosing the early contact'
    render(root,folder,split,version='V124',baseline='V120',inset=overlay,detail=detail,
           heading=title,preview_index=preview,
           group_label=split.upper()+(' LANE' if split in ('west','east') else ' FRICTION'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=FAMILIES)
    encode(**vars(cli.parse_args()))
