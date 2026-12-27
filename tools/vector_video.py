"""Compose the four live V104 studio recordings and synchronized RGB-D feedback."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from pose_lab.audit import read
from vector_lab.robot import FAMILIES
from vector_render import ranking,source
from tools.passage_video import plan_map
from tools.refine_video import render
from tools.sequence_video import BG,INK,MINT,SUB,font


def fan(canvas,x,y,screen,issued):
    """Show nominal XY segments in one fitted view, without adjusting individual strokes."""
    proposals = screen['proposals']
    if not proposals:
        return
    scale = 3
    c = Image.new('RGB',(280*scale,186*scale),BG)
    d = ImageDraw.Draw(c)
    def label(a,b,msg,color,size=15):
        d.text((a*scale,b*scale),msg,fill=color,font=font(size*scale,1),anchor='lm')
    all_cmds = [p['command'][:4] for p in proposals]+[issued[:4]]
    xy = np.array(all_cmds).reshape(-1,2,2)
    lo,hi = xy.min((0,1)),xy.max((0,1))
    zoom = min(244./max(hi[0]-lo[0],.01),95./max(hi[1]-lo[1],.01))
    xy = ((xy-(lo+hi)/2.)*[zoom,-zoom]+[140.,92.])*scale
    for i in range(7):
        a = scale*(20+40*i)
        d.line([a,40*scale,a,144*scale],fill='#213747',width=scale)
    for b in [42,92,142]:
        d.line([18*scale,b*scale,262*scale,b*scale],fill='#213747',width=scale)
    blue = '#88bcff'
    for keep in (False,True):
        for (u,v),p in zip(xy[:-1],proposals,strict=True):
            if p['kept']==keep:
                d.line([tuple(u),tuple(v)],fill=blue if keep else '#637786',width=scale*(2 if keep else 1))
    a,b = xy[-1]
    ray = b-a
    ray /= np.linalg.norm(ray)
    wing = np.array([ray[1],-ray[0]])*scale*6
    center = b-12*scale*ray
    d.line([tuple(a),tuple(center)],fill=MINT,width=4*scale)
    d.polygon([tuple(center-wing),tuple(center+wing),tuple(b)],fill=MINT)
    d.ellipse([*(a-4*scale),*(a+4*scale)],fill=MINT)
    label(15,20,f"V101   /   {screen['kept']} OF {screen['generated']} KEPT",INK)
    label(15,165,'Dropped',SUB,14)
    label(112,165,'Kept',blue,14)
    label(190,165,'Issued',MINT,14)
    canvas.paste(c.resize((280,186),Image.Resampling.LANCZOS),(x,y))


def risk(scores):
    if scores['world_skipped']:
        return 'V102 skipped    /    clear ranking'
    if scores['tail_prob'] is None:
        return 'Only one feasible candidate'
    return f"V102 Pr(error > 30°)        {scores['tail_prob']:5.1%}"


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
        v = h['vector']
        fees = dict(h['lateral']['rows'][j],world_skipped=h['tandem']['world_skipped'])
        body = ['YELLOW TARGET','RED NEIGHBOR','GREEN NEIGHBOR'][h['body']]
        title = f'{index+1:02d}   /   {body}'
        if index==1:
            first = f"Learned strokes kept     {v['kept']:2d} / {v['generated']}"
            second = 'Chosen stroke     '+('Learned' if v['selected'] else 'Conventional')
            fan(image,54,134,v,plan['commands'][0])
        else:
            first = f"Strokes kept     {v['retained']} of {v['candidates']}"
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
    v = h['vector']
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
    render(root,folder,split,version='V104',baseline='V46',inset=overlay,detail=detail,
           heading='How does the arm choose a stroke?',preview_index=preview,
           group_label=split.upper()+(' LANE' if split in ('west','east') else ' FRICTION'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('split',choices=FAMILIES)
    encode(**vars(cli.parse_args()))
