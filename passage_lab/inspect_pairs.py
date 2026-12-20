"""Build the standalone, stroke-aligned Franka results browser from scored test pairs."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from object_lab.observations import digest
from pose_lab.audit import read
from pose_lab.geometry import CELL
from refine_lab.score_metrics import outcome
from .robot import arm_layout, protocol


def track(stem, expected=None, *, detail=None):
    plans = read(stem.with_suffix('.json'))['plans']
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as archive:
        z = {key: archive[key] for key in ('state', 'ticks', 'goal', 'contact', 'actions', 'paddle')}
    row, strokes, _ = outcome(z)
    if expected is not None:
        for key in ('success', 'final_mm', 'peak_mm'):
            np.testing.assert_allclose(row[key], expected[key], rtol=0., atol=1.e-8)
    state, goal = z['state'].astype(float), z['goal']
    direction = goal-state[0, 0, :2]
    direction /= np.linalg.norm(direction)
    poses = state[z['ticks']]
    rotations = Rotation.from_quat(poses[..., 3:7].reshape(-1, 4)).as_matrix()
    theta = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0]).reshape(len(poses), 3, 1)
    points = np.concatenate([(poses[..., :2]*1000).round(2), theta.round(4)], axis=2)
    frames = []
    for j, tick in enumerate(z['ticks']):
        frame = dict(pose=points[j].tolist(), peak=0., forecast=[], path=[], route='reset', ms=0., hz=0.,
                     error=round(1000*np.linalg.norm(poses[j, 0, :2]-goal), 2),
                     short=round(1000*(goal-poses[j, 0, :2])@direction, 2))
        if j:
            action = plans[j-1]
            trace = action.get('horizon', action.get('sequence', {}))
            lo = int(z['ticks'][j-1])
            # Preserve bends in the path, but drop stationary samples.
            trail = 1000*state[lo:tick+1, 0, :2]
            path = [trail[0]]
            for center in trail[1:]:
                if np.sum((center-path[-1])**2) >= 1.:
                    path.append(center)
            frame.update(peak=round(strokes[j-1]['cumulative_peak_mm'], 3),
                         breach=strokes[j-1]['cumulative_peak_mm'] > 20.,
                         hit=strokes[j-1]['miss_mm'] <= 10.,
                         contact=strokes[j-1]['pair_contact'],
                         route=trace.get('route', 'probe'),
                         path=np.asarray(path+[trail[-1]]).round(1).tolist(),
                         forecast=(1000*np.asarray(action['predicted'])[:, 0, :2]).round(2).tolist(),
                         ms=round(action['planning_ms'], 1), hz=action['requested_hz'])
            if detail:
                frame.update(detail(action, trace, goal))
        frames.append(frame)
    return dict(frames=frames, success=bool(row['success']), goal=(1000*goal).round(2).tolist())


def export(root, *, schedule=protocol, detail=None):
    study = read(root/'scores/paired.json')
    sources = read(root/'scores/sources.json')
    modes, _, scheduled = schedule('paired')
    roster = [(s, i) for s in ('low', 'high') for i in range(len(scheduled(s)))]
    if [(c['split'], c['case']) for c in study['cases']] != roster:
        raise ValueError('Missing or shuffled pair')
    rows = []
    for case in study['cases']:
        s, i = case['split'], case['case']
        pair = []
        for mode in modes:
            stem = root/'paired'/s/f'{mode}-{i:03d}'
            for suffix in ('.json', '.npz'):
                p = stem.with_suffix(suffix)
                if digest(p) != sources[p.relative_to(root).as_posix()]:
                    raise ValueError(f'Changed source {p}')
            pair.append(track(stem, case[mode], detail=detail))
        if pair[0]['goal'] != pair[1]['goal']:
            raise ValueError('Mismatched goals')
        rows.append(dict(name=f'{s.capitalize()}  {i:03d}', pair=pair))
    shapes = {s.capitalize(): [(1000*np.asarray(c)).round(3).tolist() for c in arm_layout(s)]
              for s in ('low','high')}
    return dict(rows=rows, shapes=shapes, cell=1000*CELL)


def page(payload):
    template = Path(__file__).with_name('inspect_pairs.html').read_text(encoding='utf8')
    data = json.dumps(payload, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    return template.replace('/*PAYLOAD*/', data)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    body = page(export(args.root))
    (args.root/'inspect.html').write_text(body, encoding='utf8', newline='\n')
    print('Wrote', len(body.encode('utf8')), 'bytes')
