"""Draw the V76 comparisons and export a standalone paired trajectory viewer."""
from argparse import ArgumentParser
from pathlib import Path

from cycle_lab import score_figure as cycle
from pose_lab.audit import read
from . import robot
from .score_protocol import CONTROLS, DESIGN, pending, verify_cases
from .score_report import check

POLICIES = (('v46', 'V46', cycle.BLUE), ('full', 'V76', cycle.GREEN))
NAMES = ('No staging', 'No world update', 'No V75 costs', 'Fixed budget', 'V76 full')


def checked(study, block):
    verify_cases(study, block)
    for mode in DESIGN[block][2]:
        check([r[mode] for r in study['cases']], study[mode])
    return study['cases']


def payload(root, study, *, bench=robot, version='V76'):
    verify_cases(study, 'paired')
    data = cycle.payload(root, study, bench=bench, version=version)
    for row, case in zip(data['rows'], study['cases'], strict=True):
        q = case['full']
        if pending(q) and pending(case['v46']):
            row['tags'].append('shared')
        for mode, trial in zip(('v46', 'full'), row['pair'], strict=True):
            for j, event in enumerate(case[mode]['post_probe'], start=2):
                if event['descent']:
                    row['tags'].append('descent')
                    frame = trial['frames'][j]
                    frame['detail'] += f" · Contact on descent {event['descent_ns']:.4f} N·s"
            if case[mode]['status'] == 'lost pose':
                row['tags'].append('tracking')
                frame = trial['frames'][-1]
                frame['detail'] = frame.get('detail', '')+" · Stopped after RGB-D tracking loss"
        for s in q['searches']:
            if s['budget_level'] == 'deep' and 'deep' not in row['tags']:
                row['tags'].append('deep')
            if not s['queue_length']:
                continue
            frame = row['pair'][1]['frames'][s['stroke']+1]
            frame['detail'] += f" · {s['budget_level'].capitalize()} budget"
            if s['backward']:
                frame['detail'] += (f" · {s['staging_rays']} staging rays, {s['move_rays']} neighbor rays"
                                    f" · {s['selected_lanes']} of 35 next contacts accessible")
                if s['observed_lanes'] is not None:
                    frame['detail'] += f" · {s['observed_lanes']} on next RGB-D frame"
                    if s['selected_lanes'] and not s['observed_lanes']:
                        row['tags'].append('blocked')
                if s['staging_selected'] or s['move_selected']:
                    row['tags'].append('via')
                    frame['detail'] += " · Matched a backward proposal"
                if s['selected_body']:
                    row['tags'].append('moving')
                    frame['detail'] += " · Neighbor push"
                if s['stage_changed']:
                    row['tags'].append('stage')
                    frame['detail'] += " · Access cost changed the command"
    return data


def viewer(root, study, *, version='V76', data=None, extra=''):
    filters = ('<option value="stage">V76 access cost changed the action</option>'
               '<option value="moving">V76 aimed at a neighbor on push 3 or 4</option>'
               '<option value="blocked">V76 predicted access, observed none</option>'
               '<option value="via">V76 action matched a backward proposal</option>'
               '<option value="tracking">Stopped after tracking loss</option>'
               '<option value="descent">Contact on descent after probe</option>'
               '<option value="deep">V76 used a deep search</option>'
               '<option value="shared">Both pending after push 4</option>')
    cycle.viewer(root, study, data=payload(root, study) if data is None else data,
                 filters=extra+filters.replace('V76', version))


def render(primary, ablation, output):
    cycle.render(primary, ablation, output, policies=POLICIES, controls=CONTROLS, names=NAMES, auditor=checked)


def rollout(report, output):
    cycle.rollout(report, output, version='V76')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    primary, controls = [read(args.root/f'scores/{name}.json') for name in ('paired', 'ablate')]
    render(primary, controls, args.root/'franka.png')
    viewer(args.root, primary)
    rollout(read(args.root/'rollout.json')['paired']['full'], args.root/'rollout.png')
    print('Wrote franka.png, rollout.png and inspect.html')
