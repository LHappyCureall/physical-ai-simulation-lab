"""V48 paired studio trials with live estimated friction and backward cost."""
from argparse import ArgumentParser
from pathlib import Path

from PIL import ImageDraw

from tools.refine_video import render
from tools.sequence_video import BG, INK, MINT, SUB, font
from tools.passage_video import plan_map


def overlay(image, z, plan, index, tick, done):
    plan_map(image, z, plan, index, tick, done)
    if done:
        return
    draw = ImageDraw.Draw(image, 'RGBA')
    draw.rounded_rectangle((54, 538, 388, 638), 12, fill=BG+'ed')
    draw.text((69, 549), 'FRICTION ESTIMATE', font=font(17, 1), fill=SUB)
    text = f"{plan['estimated_friction']:.3f}" if index else 'Probe'
    draw.text((371, 549), text, font=font(19, 2), fill=INK, anchor='ra')
    draw.text((69, 578), 'Adaptation gain', font=font(18, 0), fill=INK)
    adapt = plan.get('horizon', {}).get('adapt', 0.)
    draw.text((371, 578), f'{adapt:.0%}', font=font(19, 2), fill=MINT, anchor='ra')
    draw.rectangle((70, 613, 371, 621), fill='#354858')
    if adapt:
        draw.rectangle((70, 613, 70+301*adapt, 621), fill=MINT)


def explain(plan):
    if 'horizon' not in plan:
        return 'Estimate mass and friction from the probe'
    h = plan['horizon']
    f = h['finalists'][h['selected']]
    return f"Backward cost   {f['backward_mm']:.1f} mm    /    Depth   {h['h']}"


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('capture', type=Path)
    cli.add_argument('split', choices=('low', 'high'))
    args = cli.parse_args()
    render(args.root, args.capture, args.split, baseline='V46', version='V48',
           heading='Planning backward from the goal', inset=overlay,
           detail=explain, preview_index=1)
