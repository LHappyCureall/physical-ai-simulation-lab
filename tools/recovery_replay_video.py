"""Synchronized V88 and V46 replays with the risk score before the second push."""
from argparse import ArgumentParser
from pathlib import Path

from recovery_lab import robot
from recovery_render import select
from tools import budget_replay_video as movie
from tools.fork_replay_video import prepare as frame_map
from tools.stage_replay_video import caption as previous


def prepare(rows,meta):
    frame_map(rows,meta)
    meta['challenger'] = 'V88    Recovery MPC'
    end = meta['full']['pushes']
    later = [s['push'] for s in meta['full']['stages'][2:]
             if s['without_recovery']['command_change']]
    return sorted({min(2,end),later[-1] if later else end})


def caption(meta,t):
    if t<meta['full']['end_tick']:
        s = next(p for p in reversed(meta['full']['stages']) if p['tick']<=t)
        k = s['push']
        if k==1 or (s['first_descent_contact_tick'] is not None and t>=s['sweep_tick']):
            label,line = previous(meta,t)
            return label,line.replace('V76','V88')
        if k==2:
            if s['without_safety']['command_change']:
                return 'PUSH 2',(f"Without the safety cost, risk scores {s['alternate_hazard']:.3f} (dashed). "
                                 f"V88 selects a stroke scoring {s['hazard']:.3f} (solid).")
            if s['safe_selected']:
                return 'PUSH 2',(f"V88 selects one of {s['safe_rays']} new approaches. "
                                 f"The chosen stroke has a drift risk score of {s['hazard']:.3f}.")
            return 'PUSH 2',(f"V88 checks {s['safe_rays']} extra approaches. "
                             f"The selected stroke has a drift risk score of {s['hazard']:.3f}.")
        label = 'LAST PUSH' if k==5 else f'PUSH {k}'
        if s['without_recovery']['command_change']:
            return label,("The recovery score changes the stroke. "
                          f"V88 forecasts {s['forecast_mm']:.2f} mm of target error after this push.")
        if s['recovery_selected']:
            return label,(f"V88 chooses one of {s['recovery_rays']} recovery proposals. "
                          f"The expected target error is {s['forecast_mm']:.2f} mm.")
        if s['body']:
            item = 'red' if s['body']==1 else 'green'
            return label,(f"V88 aims at the {item} neighbor. The next push has an estimated "
                          f"{s['capacity_mm']:.1f} mm of forward reach.")
        if k==3:
            return label,(f"V88 adjusts the predicted heading by {s['yaw_delta_deg']:+.2f} degrees. "
                          f"Estimated reach on the next push is {s['capacity_mm']:.1f} mm.")
        if k==4:
            return label,(f"V88 forecasts {s['forecast_mm']:.2f} mm left after this stroke. "
                          f"The reach estimate leaves {s['residual_mm']:.2f} mm after push five.")
        return label,(f"After RGB-D feedback, V88 predicts {s['forecast_mm']:.2f} mm of error. "
                      "The target must finish within 10 mm.")
    label,line = movie.explanation(meta,t)
    return label,line.replace('V60','V88')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('capture',type=Path)
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    movie.encode(args.root,args.capture,args.out or args.root,selector=select,layout=robot.arm_layout,
                 caption=caption,prepare=prepare)
