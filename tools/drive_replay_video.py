"""Align measured V46/V80 recordings and compare remaining travel with the goal tolerance."""
from argparse import ArgumentParser
from pathlib import Path

from drive_lab import robot
from drive_render import select
from tools import budget_replay_video as movie
from tools.fork_replay_video import prepare as frame_map
from tools.stage_replay_video import caption as previous


def prepare(rows,meta):
    focus = frame_map(rows,meta)
    meta['challenger'] = 'V80    Travel planner'
    return focus


def caption(meta,t):
    if t < meta['full']['end_tick']:
        s = next(p for p in reversed(meta['full']['stages']) if p['tick']<=t)
        k = s['push']
        if k==1 or (s['first_descent_contact_tick'] is not None and t>=s['sweep_tick']):
            label,line = previous(meta,t)
            return label,line.replace('V76','V80')
        if k==2:
            count = s['unsafe_removed']
            name = 'pose' if count==1 else 'poses'
            return 'PUSH 2',(f"V80 filters out {count} starting {name}. "
                             f"The selected approach has {s['clearance_mm']:.2f} mm of estimated clearance.")
        if k==3:
            return 'PUSH 3',(f"V80 predicts {s['lanes']} of 35 open approaches. "
                             f"It estimates a travel limit of {s['capacity_mm']:.1f} mm for the next push.")
        if k==4:
            if s['without_drive']['body']!=s['body']:
                names = ('yellow target','red neighbor','green neighbor')
                other = names[s['without_drive']['body']]
                return 'PUSH 4',(f"The travel score switches the plan from pushing the {other} "
                                 f"to pushing the {names[s['body']]}.")
            if s['without_drive']['command_change']:
                return 'PUSH 4',("The travel score changes the fourth push. "
                                 f"V80 forecasts {s['forecast_mm']:.2f} mm left after this push.")
            if s['without_guard']['command_change']:
                return 'PUSH 4',("The risk score changes the fourth push. "
                                 f"The selected descent gap is {s['clearance_mm']:.2f} mm.")
            if s['planned_strokes']==2:
                return 'PUSH 4',(f"V80 forecasts {s['forecast_mm']:.2f} mm left after this push "
                                 f"and {s['queue_end_mm']:.2f} mm after the queued final push.")
            return 'PUSH 4',(f"V80 forecasts {s['forecast_mm']:.2f} mm left after this push. "
                             f"The optimistic finish estimate is {s['residual_mm']:.2f} mm.")
        if k==5:
            initial = meta['full']['stages'][3]
            if s['without_drive']['command_change']:
                return 'LAST PUSH',("The travel score changes the final push. "
                                    f"V80 predicts {s['forecast_mm']:.2f} mm of error. The limit is 10 mm.")
            if s['without_guard']['command_change']:
                return 'LAST PUSH',("The risk score changes the final push. "
                                    f"V80 predicts {s['forecast_mm']:.2f} mm of error. The limit is 10 mm.")
            if initial['planned_strokes']==2:
                return 'LAST PUSH',(f"After RGB-D feedback the forecast shifts from "
                                    f"{initial['queue_end_mm']:.2f} to {s['forecast_mm']:.2f} mm. "
                                    "The goal tolerance is 10 mm.")
            return 'LAST PUSH',(f"After RGB-D feedback, V80 predicts {s['forecast_mm']:.2f} mm "
                                "of final error. The goal tolerance is 10 mm.")
    label,line = movie.explanation(meta,t)
    return label,line.replace('V60','V80')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('capture',type=Path)
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    movie.encode(args.root,args.capture,args.out or args.root,selector=select,layout=robot.arm_layout,
                 caption=caption,prepare=prepare)
