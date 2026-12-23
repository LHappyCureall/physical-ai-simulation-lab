"""Compose an original V76 side-camera trial with the RGB-D feed and live search counts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from stage_lab.robot import FAMILIES
from tools.clearance_video import overlay as probe
from tools.passage_video import plan_map
from tools.refine_video import render
from tools.sequence_video import BG, EDGE, INK, MINT, SUB, font


def overlay(image, z, plan, index, tick, done):
    if index == 0 or done:
        return probe(image, z, plan, index, tick, done)
    plan_map(image, z, plan, index, tick, done)
    draw = ImageDraw.Draw(image, 'RGBA')
    draw.rounded_rectangle((54, 503, 439, 638), 11, fill=BG+'ef')
    h = plan['horizon']
    f = h['finalists'][h['selected']]
    if h['backward']:
        count = f['lanes']
        if not 0 <= count <= 35:
            raise ValueError('Unexpected contact grid')
        title = 'NEXT TARGET CONTACT'
        line = f"Predicted openings    {count:2d} / 35"
        # This strip shows a count only. The trace contains no per-ray labels.
        for j in range(35):
            x = 72+j*10
            draw.rectangle((x, 595, x+6, 611), fill=MINT if j < count else EDGE)
    else:
        title = 'TARGET FORECAST'
        miss = 1000*np.linalg.norm(np.asarray(f['path'][0][0][:2])-z['goal'])
        line = f"Predicted error     {miss:6.2f} mm"
        draw.text((71, 606), f"Kept / screened      {h['kept']:3d} / {h['screened']}",
                  fill=INK, font=font(18, 2), anchor='lm')
    draw.text((71, 529), f"{index+1:02d}   /   {title}", fill=MINT, font=font(17, 1), anchor='lm')
    draw.text((71, 566), line, fill=SUB, font=font(18, 2), anchor='lm')


def detail(plan):
    if 'clearance' in plan:
        return ('Adjust the probe for 8 mm of clearance' if plan['clearance']['modified']
                else 'The approach clears the 8 mm margin')
    h = plan['horizon']
    level = h['budget_level'].capitalize()
    if h['backward']:
        return f"{level} search    /    {h['move_rays']} neighbor proposals"
    return f"{level} search    /    {sum(f['feasible'] for f in h['finalists'])} feasible plans"


def encode(root, split):
    if split not in FAMILIES or any((root/f'{split}-pair.{s}').exists() for s in ('mp4', 'png')):
        raise ValueError('Use a fresh family output')
    folder = root/'paired'/split
    with np.load(folder/'full-000.npz', allow_pickle=False) as z:
        preview = min(3, len(z['actions'])-1)
    if preview < 0:
        raise ValueError('No studio action')
    render(root, folder, split, version='V76', baseline='V46', inset=overlay, detail=detail,
           heading='Leaving room for the next push', preview_index=preview,
           group_label=split.upper()+(' LANE' if split in ('west', 'east') else ' FRICTION'))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('split', choices=FAMILIES)
    encode(**vars(cli.parse_args()))
