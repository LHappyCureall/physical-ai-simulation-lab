"""Encode the two recorded V64/V46 Franka comparisons, showing probe and terminal decisions."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from clearance_lab import robot
from clearance_render import select
from pose_lab.geometry import CELL, HEIGHT
from tools import budget_replay_video as movie


def prepare(rows,meta):
    """A fixed common map window includes every body throughout both recorded runs."""
    meta['challenger'] = 'V64    Reach planner'
    layout = robot.arm_layout(meta['split'])
    radii = np.array([np.hypot(np.linalg.norm(a,axis=1).max()+CELL/np.sqrt(2.),HEIGHT/2)
                      for a in layout])
    anchors = [np.array([meta['clearance']['original'][:4]]).reshape(-1,2)]
    for r in rows.values():
        center = r['state'][:,:,:2]
        anchors.extend(((center-radii[None,:,None]).min((0,1))[None],
                        (center+radii[None,:,None]).max((0,1))[None],
                        r['actions'][:,:4].reshape(-1,2),r['goal'][None]+np.array([[-.01],[.01]])))
    points = np.vstack(anchors)
    bounds = np.vstack((points.min(0),points.max(0)))
    meta['map_window'] = [*bounds.mean(0),*(np.ptp(bounds,axis=0)+.022)]
    last = len(rows['full']['actions'])
    if meta['direction']=='gain' and meta['clearance']['modified']:
        return sorted({1,last})
    return list(range(max(1,last-1),last+1))


def caption(meta,t):
    stages = meta['full']['stages']
    if t<meta['full']['end_tick']:
        current = next(p for p in reversed(stages) if p['tick']<=t)
        k = current['push']
        if k==1:
            c = meta['clearance']
            tick = meta['v46']['probe']['first_tick']
            if tick is not None and tick<t and not meta['full']['probe']['on_descent']:
                return 'PROBE','V46 contacts an object on descent. V64 lowers its paddle clear of all three objects.'
            if c['modified']:
                return 'PROBE',(f"V64 revises the probe. Estimated descent clearance "
                                f"rises from {c['before_mm']:.1f} to {c['after_mm']:.1f} mm.")
            return 'PROBE',f"V64 keeps its first stroke. Estimated descent clearance is {c['after_mm']:.1f} mm."
        if k>=4 and current['rays']:
            return f'PUSH {k}',(f"V64 adds {current['rays']} approaches. The selected plan scores "
                                f"{current['reach']:.2f} for reaching the goal within the remaining budget.")
    label,line = movie.explanation(meta,t)
    return label,line.replace('V60','V64')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('capture',type=Path)
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    movie.encode(args.root,args.capture,args.out or args.root,selector=select,layout=robot.arm_layout,
                 caption=caption,prepare=prepare)
