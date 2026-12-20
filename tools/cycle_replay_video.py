"""Show the V72 world-model forecast alongside the measured V46 and V72 execution traces."""
from argparse import ArgumentParser
from pathlib import Path

from cycle_lab import robot
from cycle_render import select
from tools import budget_replay_video as movie
from tools import fork_replay_video as previous


def prepare(rows,meta):
    focus = previous.prepare(rows,meta)
    meta['challenger'] = 'V72    World model'
    return focus


def caption(meta,t):
    if t<meta['full']['end_tick']:
        stage = next(p for p in reversed(meta['full']['stages']) if p['tick']<=t)
        k = stage['push']
        if k==4:
            engine = 'GPU' if stage['gpu'] else 'CPU'
            return 'PUSH 4',(f"V72 adds {stage['generated']} proposals. The {engine} keeps "
                            f"{stage['kept']} of {stage['screened']} candidates for the solver.")
        if k==5:
            return 'LAST PUSH',(f"The model revises the predicted target error from "
                                f"{stage['forecast_before_mm']:.2f} to {stage['forecast_mm']:.2f} mm. "
                                "The limit is 10 mm.")
        if k==3:
            other = meta['v46']['stages']
            if len(other)>=3 and bool(stage['body'])!=bool(other[2]['body']):
                mover,pusher = ('V72','V46') if stage['body'] else ('V46','V72')
                return 'PUSH 3',(f"{mover} chooses a neighbor on its third push. "
                                 f"{pusher} keeps pushing the yellow target.")
            return 'PUSH 3',(f"V72 adjusts its target forecast by {stage['xy_delta_mm']:.2f} mm "
                             f"in XY and {stage['yaw_delta_deg']:+.2f} degrees in yaw.")
    label,line = previous.caption(meta,t)
    return label,line.replace('V68','V72')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('capture',type=Path)
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    movie.encode(args.root,args.capture,args.out or args.root,selector=select,layout=robot.arm_layout,
                 caption=caption,prepare=prepare)
