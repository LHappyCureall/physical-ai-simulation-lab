"""Offline first-probe clearance and contact audit. Retain every paired V56 and V60 reset."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.geometry import CELL, HEIGHT, PADDLE
from terminal_lab import robot as v56
from . import robot as v60

PHASES = ('approach', 'descend', 'push', 'lift', 'park', 'settle')
THRESHOLDS = dict(contact_ns=1.e-7, high_ns=1., short_mm=10., near_mm=2.)
FLAGS = ('nominal_overlap', 'at_descent_overlap', 'projected', 'near_overlap',
         'descent_contact', 'high_impulse', 'short_motion', 'all_three', 'affected')
MODES = ('v46', 'full')


def tool_frame(joints):
    """Panda base-to-hand kinematics, then the 155 mm rigid pusher offset."""
    q = np.asarray(joints, dtype=float)
    if q.ndim != 2 or q.shape[1] < 7 or not np.isfinite(q).all():
        raise ValueError('Expected finite Panda joint samples')
    frame = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    center = np.zeros((len(q), 3))
    # Each URDF origin translates in the parent frame before the Rx twist and Rz joint.
    origins = ((0., 0., .333), (0., 0., 0.), (0., -.316, 0.), (.0825, 0., 0.),
               (-.0825, .384, 0.), (0., 0., 0.), (.088, 0., 0.))
    for j, turn in enumerate((0, -1, 1, 1, -1, 1, 1)):
        center += frame@np.array(origins[j])
        frame = frame@Rotation.from_euler('x', turn*np.pi/2).as_matrix()
        frame = frame@Rotation.from_euler('z', q[:, j]).as_matrix()
    frame = frame@Rotation.from_euler('z', -np.pi/4).as_matrix()
    center += (.107+.155)*frame[:, :, 2]
    return center, frame


def gaps(poses, cells, tcp, hand):
    """Signed XY separation of projected boxes and vertical bottom-to-top clearance in mm.

    An arbitrary 3D box projects onto the plane as a sum of three line segments.
    Testing normals to all six projected generators covers the two polygons exactly.
    Positive means a separating axis exists. The value is an axis gap, not a range.
    """
    poses, cells, tcp, hand = [np.asarray(v, float) for v in (poses, cells, tcp, hand)]
    n = len(poses)
    if (poses.shape != (n, 7) or cells.ndim != 2 or cells.shape[1] != 2 or not len(cells)
            or tcp.shape != (n, 3) or hand.shape != (n, 3, 3)
            or any(not np.isfinite(v).all() for v in (poses, cells, tcp, hand))):
        raise ValueError('Invalid rigid body or tool pose')
    body = Rotation.from_quat(poses[:, 3:]).as_matrix()
    centers = poses[:, None, :3]+cells@body[:, :, :2].transpose(0, 2, 1)
    tile_axes = body*(np.array([CELL, CELL, HEIGHT])/2.)
    tool_axes = hand*(np.array(PADDLE)/2.)
    edges = np.concatenate((tile_axes, tool_axes), 2)[:, :2, :].transpose(0, 2, 1)
    normals = edges[:, :, ::-1]*[-1., 1.]
    lengths = np.linalg.norm(normals, axis=-1)
    normals /= np.maximum(lengths[:, :, None], 1.e-12)
    radius = np.abs(normals@edges.transpose(0, 2, 1)).sum(2)
    separation = np.abs((centers[:, :, :2]-tcp[:, None, :2])@normals.transpose(0, 2, 1))-radius[:, None]
    separation = np.where(lengths[:, None, :] > 1.e-12, separation, -np.inf)
    xy = separation.max(2).min(1)
    top = centers[:, :, 2].max(1)+np.abs(tile_axes[:, 2]).sum(1)
    bottom = tcp[:, 2]-np.abs(tool_axes[:, 2]).sum(1)
    return 1000*xy, 1000*(bottom-top)


def diagnostic(z, cells):
    """Use only first-stroke measurements. Pre-contact states stop before the impulse step."""
    end = int(z['ticks'][1])
    phase, hit = z['phase'][:end], z['paddle'][:end].astype(float)
    state = z['state'][:end+1, 0, :7].astype(float)
    tcp, command = z['tcp'][:end+1].astype(float), z['actions'][0].astype(float)
    if (float(z['hz']) != 240. or not np.array_equal(np.unique(phase), np.arange(6))
            or (np.diff(phase.astype(int)) < 0).any() or hit.shape != (end, 3)
            or (hit < 0.).any() or not np.isfinite(hit).all() or not np.isfinite(state).all()
            or not np.isfinite(tcp).all() or command.shape != (5,) or not np.isfinite(command).all()):
        raise ValueError('Invalid first stroke')
    start, push = [int(np.flatnonzero(phase == i)[0]) for i in (1, 2)]
    impulse = hit[:, 0]
    active = np.flatnonzero(impulse > THRESHOLDS['contact_ns'])
    first = int(active[0]) if len(active) else None
    if first is not None and first < start:
        raise ValueError('Contact before the descent check')
    stop = min(first, push) if first is not None else push
    samples = slice(start, stop+1)
    xyz, rotation = tool_frame(z['q'][samples])
    error = 1000*np.linalg.norm(xyz-tcp[samples], axis=1).max()
    if error > .25:
        raise ValueError('Reconstructed pusher differs from recorded TCP by more than 0.25 mm')
    xy, vertical = gaps(state[samples], cells, tcp[samples], rotation)
    nominal = np.array([[*command[:2], tcp[start, 2]]])
    commanded = float(gaps(state[start:start+1], cells, nominal, np.diag([1., -1., -1.])[None])[0][0])
    near = xy[vertical <= THRESHOLDS['near_mm']]
    phase_sum = {p: float(impulse[phase == i].sum()) for i, p in enumerate(PHASES)}
    shift = float(1000*np.linalg.norm(state[-1, :2]-state[0, :2]))
    total = float(impulse.sum())
    descend = bool(((phase == 1) & (impulse > THRESHOLDS['contact_ns'])).any())
    high = total >= THRESHOLDS['high_ns']
    short = shift < THRESHOLDS['short_mm']
    flags = dict(nominal_overlap=commanded <= 0., at_descent_overlap=bool(xy[0] <= 0.),
                 projected=bool(xy.min() <= 0.), near_overlap=bool(len(near) and near.min() <= 0.),
                 descent_contact=descend, high_impulse=high, short_motion=short,
                 all_three=descend and high and short, affected=descend or high or short)
    return dict(flags=flags, command=command.tolist(), nominal_gap_mm=commanded,
                descent_start_gap_mm=float(xy[0]), min_gap_mm=float(xy.min()),
                min_near_gap_mm=float(near.min()) if len(near) else None,
                pre_step=stop, pre_gap_mm=float(xy[-1]), pre_vertical_mm=float(vertical[-1]),
                pre_dx_mm=float(1000*(tcp[stop, 0]-command[0])),
                pre_dy_mm=float(1000*(tcp[stop, 1]-command[1])),
                pre_tcp_z_mm=float(1000*tcp[stop, 2]), push_start_z_mm=float(1000*tcp[push, 2]),
                tcp_check_mm=float(error), first_tick=first,
                first_phase=PHASES[phase[first]] if first is not None else None,
                phase_ns=phase_sum, impulse_ns=total, hand_ns=float(hit.sum()),
                active_ticks=len(active), peak_step_ns=float(impulse.max()), shift_mm=shift)


def measure(folder, scene, case, initial, goal, cells):
    rows = {}
    for mode in MODES:
        stem = folder/f'{mode}-{case:03d}'
        log = read(stem.with_suffix('.json'))
        if (log['split'], log['case'], log['mode']) != (scene, case, mode):
            raise ValueError('Unknown probe recording')
        with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
            np.testing.assert_allclose(z['initial'], initial, atol=1.e-7, rtol=0.)
            np.testing.assert_allclose(z['goal'], goal, atol=1.e-7, rtol=0.)
            result = diagnostic(z, cells)
        np.testing.assert_allclose(result['command'], log['plans'][0]['commands'][0], atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(result['hand_ns'], log['hand_impulse_Ns'][0], atol=1.e-7, rtol=0.)
        result['source'] = {ext: digest(stem.with_suffix('.'+ext)) for ext in ('npz', 'json')}
        rows[mode] = result
    delta = np.abs(np.array(rows['v46']['command'])-rows['full']['command'])
    return dict(scene=scene, case=case, **rows, command_delta_mm=float(1000*delta[:4].max()),
                duration_delta_ms=float(1000*delta[-1]))


def summary(rows):
    result = {}
    for group, modes in [('v46', ('v46',)), ('full', ('full',)), ('pooled', MODES)]:
        records = [r[m] for r in rows for m in modes]
        counts = {k: sum(r['flags'][k] for r in records) for k in FLAGS}
        fields = ('nominal_gap_mm', 'min_gap_mm', 'push_start_z_mm', 'impulse_ns', 'shift_mm', 'tcp_check_mm')
        values = {k: np.percentile([r[k] for r in records], [0, 50, 100]).tolist() for k in fields}
        result[group] = dict(trials=len(records), counts=counts, min_median_max=values)
    ids = {k: [f"{r['scene']}/{r['case']:03d}" for r in rows if any(r[m]['flags'][k] for m in MODES)]
           for k in FLAGS}
    both = {k: sum(all(r[m]['flags'][k] for m in MODES) for r in rows) for k in FLAGS}
    return dict(layouts=len(rows), either=ids, both=both, **result,
                max_command_delta_mm=max(r['command_delta_mm'] for r in rows),
                max_duration_delta_ms=max(r['duration_delta_ms'] for r in rows))


def study(root, bench, scenes):
    modes, specs, generate = bench.protocol('paired')
    if tuple(modes) != MODES:
        raise ValueError('Require paired baseline and full recordings')
    rows, by_scene = [], {}
    for scene in scenes:
        folder = root/'paired'/scene
        meta = read(folder/'manifest.json')
        expected = [f'{m}-{i:03d}' for i in range(specs[scene][1]) for m in MODES]
        if (meta['seed'] != specs[scene][0] or meta['recordings'] != expected
                or meta['split'] != scene or meta['block'] != 'paired' or meta['hz'] != 240):
            raise ValueError('Incomplete paired recordings')
        cells = bench.arm_layout(scene)[0]
        cases = [measure(folder, scene, i, start, goal, cells)
                 for i, (start, goal, _) in enumerate(generate(scene))]
        by_scene[scene] = summary(cases)
        rows.extend(cases)
    if len(rows) != 108:
        raise ValueError('Expected 108 independent pairs')
    return dict(overall=summary(rows), by_scene=by_scene, cases=rows)


def audit(root, publish=False):
    destination = root/'probe.json'
    if publish and destination.exists():
        raise FileExistsError(destination)
    result = dict(thresholds=THRESHOLDS, v56=study(v56.ROOT, v56, ('low', 'high')),
                  v60=study(root, v60, v60.FAMILIES))
    if publish:
        save(destination, result)
    else:
        compare(result, read(destination), 'shared-probe audit')
    for key in ('v56', 'v60'):
        print(key, result[key]['overall']['pooled'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    audit(args.root, args.publish)
