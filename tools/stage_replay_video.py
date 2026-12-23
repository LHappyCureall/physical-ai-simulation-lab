"""Compare measured V46 and V76 trajectories with the planned openings for the next push."""
from argparse import ArgumentParser
from pathlib import Path

from stage_lab import robot
from stage_render import select
from tools import budget_replay_video as movie
from tools.clearance_replay_video import caption as probe_caption
from tools.fork_replay_video import prepare as frame_map


def prepare(rows, meta):
    """Pause on both staging decisions when available, otherwise the last two V76 pushes."""
    last = frame_map(rows, meta)
    meta['challenger'] = 'V76    Contact planner'
    return [3, 4] if meta['full']['pushes'] >= 4 else last


def caption(meta, t):
    if t < meta['full']['end_tick']:
        stage = next(p for p in reversed(meta['full']['stages']) if p['tick'] <= t)
        k = stage['push']
        first = stage['first_descent_contact_tick']
        if first is not None and t >= stage['sweep_tick']:
            early = sum(stage['descent_Ns_by_body'])
            delay = (stage['sweep_tick'] - first)/meta['hz']
            return 'EARLY CONTACT', (f"V76 makes contact {delay:.2f} s before the sweep. "
                                     f"The paddle delivers {early:.3g} N·s during descent.")
        if k == 1:
            label, line = probe_caption(meta, t)
            return label, line.replace('V64', 'V76')
        if stage['backward']:
            items = ('yellow target', 'red neighbor', 'green neighbor')
            item = items[stage['body']]
            line = (f"V76 aims at the {item}. It predicts {stage['lanes']} of 35 "
                    "clear approaches for the next push.")
            older = meta['v46']['stages']
            if stage['stage_changes_command'] and stage['without_stage_body'] != stage['body']:
                other = items[stage['without_stage_body']]
                line = (f"The staging cost shifts V76 from the {other} to the {item}. "
                        f"It forecasts {stage['lanes']} of 35 openings.")
            elif len(older) >= k and older[k-1]['body'] != stage['body']:
                other = items[older[k-1]['body']]
                line = (f"V46 aims at the {other}, V76 at the {item}. "
                        f"V76 forecasts {stage['lanes']} of 35 clear approaches next.")
            elif (k == 4 and stage['lanes_before_rgbd'] is not None
                  and stage['lanes_before_rgbd'] != meta['full']['stages'][2]['lanes']):
                earlier = meta['full']['stages'][2]['lanes']
                line = (f"RGB-D shows {stage['lanes_before_rgbd']} clear approaches. V76 predicted "
                        f"{earlier} and now forecasts {stage['lanes']} of 35 after this push.")
            return f'PUSH {k}', line
        if k == 5:
            prior = meta['full']['stages'][3]
            if prior['lanes_after_rgbd'] is not None and prior['lanes_after_rgbd'] != prior['lanes']:
                return 'LAST PUSH', (f"V76 predicted {prior['lanes']} openings. RGB-D shows "
                                     f"{prior['lanes_after_rgbd']}. The new forecast is "
                                     f"{stage['forecast_mm']:.2f} mm from the goal.")
            best = stage['closest_forecast_mm']
            if best > 10.:
                return 'LAST PUSH', ("Every feasible V76 finalist predicts a miss. "
                                     f"The closest forecast is {best:.2f} mm. The limit is 10 mm.")
            return 'LAST PUSH', (f"V76 forecasts {stage['forecast_mm']:.2f} mm of final error. "
                                 "Watch whether the target stops within 10 mm.")
        if k == 2:
            return 'PUSH 2', (f"V76 keeps {stage['kept']} of {stage['screened']} candidates "
                              f"with a {stage['budget_level']} search budget.")
    label, line = movie.explanation(meta, t)
    return label, line.replace('V60', 'V76')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('capture', type=Path)
    cli.add_argument('--out', type=Path)
    args = cli.parse_args()
    movie.encode(args.root, args.capture, args.out or args.root, selector=select, layout=robot.arm_layout,
                 caption=caption, prepare=prepare)
