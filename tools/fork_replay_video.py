"""Encode selected V68 / V46 comparisons, pausing on the final two V68 decisions."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from fork_lab import robot
from fork_render import select
from pose_lab.geometry import CELL,HEIGHT
from tools import budget_replay_video as movie
from tools.clearance_replay_video import caption as probe_caption


def prepare(rows,meta):
    """Frame every rigid footprint and planned command with one shared XY range."""
    meta['challenger'] = 'V68    Branch planner'
    radii = np.array([np.hypot(np.linalg.norm(a,axis=1).max()+CELL/np.sqrt(2.),HEIGHT/2)
                      for a in meta['offsets_m']])
    points = [np.array(meta['clearance']['original'][:4]).reshape(2,2)]
    for r in rows.values():
        xy = r['state'][:,:,:2]
        points.extend(((xy-radii[None,:,None]).min((0,1)),(xy+radii[None,:,None]).max((0,1)),
                       r['actions'][:,:4].reshape(-1,2),r['goal'][None]+np.array([[-.01],[.01]])))
    for change in meta['changes']:
        points.append(np.array(change['original'][:4]).reshape(2,2))
    p = np.vstack(points)
    meta['map_window'] = [*((p.min(0)+p.max(0))/2),*(np.ptp(p,axis=0)+.022)]
    last = len(rows['full']['actions'])
    return list(range(max(1,last-1),last+1))


def caption(meta,t):
    if t<meta['full']['end_tick']:
        stage = next(p for p in reversed(meta['full']['stages']) if p['tick']<=t)
        k = stage['push']
        if k==1:
            label,line = probe_caption(meta,t)
            return label,line.replace('V64','V68')
        if k==4:
            n = stage['tested_children']
            ok = stage['future_rays']
            if n:
                return 'PUSH 4',(f'V68 tests {n} follow-up rays. After the selected push, '
                                 f'it predicts {ok} of 25 approaches will be clear.')
            return 'PUSH 4',f'V68 expects {ok} of 25 approaches to be clear after this push.'
        if k==5:
            if 'replan_xy_shift_mm' in stage:
                planned = meta['full']['stages'][3]['queue_end_mm']
                return 'LAST PUSH',(f"After RGB-D feedback, the V68 forecast shifts from {planned:.2f} "
                                    f"to {stage['forecast_mm']:.2f} mm. The goal tolerance is 10 mm.")
            return 'LAST PUSH',(f"V68 predicts {stage['forecast_mm']:.2f} mm of target error. "
                                'Both the 10 mm goal and the 20 mm drift limit apply.')
        if not stage['body'] and not any(a['push']==k for a in meta['changes']):
            return f'PUSH {k}',(f"V68 adjusts its yaw forecast by {stage['yaw_delta_deg']:+.2f} degrees. "
                                'The trace shows measured motion.')
    label,line = movie.explanation(meta,t)
    return label,line.replace('V60','V68')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('capture',type=Path)
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    movie.encode(args.root,args.capture,args.out or args.root,selector=select,layout=robot.arm_layout,
                 caption=caption,prepare=prepare)
