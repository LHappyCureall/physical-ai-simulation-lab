"""Export all eight scored RGB-D arenas to one offline, interactive V24 replay."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from constrained_lab.model import load
from constrained_lab.vision import _clearance
from recursive_lab.vision import trajectories
from tools.spatial_replay import HTML as SPATIAL_TEMPLATE, contacts
from object_lab.model import free_sensor, identify
from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from pose_lab.push import orient
from pose_lab.representation import STRIDE
from pose_lab.score import distance


METHODS = ('v22_feedback_5hz', 'open', 'feedback_5hz', 'raw_5hz')


def payload(root):
    src = root/'data'
    recording = src/'r23five.npz'
    w = load(root/'model/weights.npz')
    with np.load(recording, allow_pickle=False) as data:
        p = free_sensor(data['probe_state'][:8], data['probe_force'][:8])
    identifier = load(Path(__file__).resolve().parents[1]/'reference/spatial/model/weights.npz')
    replay = trajectories(src, w, identify(p, identifier, 5))
    scores = json.loads((root/'scores/vision.json').read_text(encoding='utf8'))
    if replay['sha'] != scores['source_sha256'] or replay['camera_sha'] != scores['camera_sha256']:
        raise ValueError('Replay inputs differ from the scored captures')
    with np.load(recording, allow_pickle=False) as data:
        truth = data['state'][:8, ::STRIDE, :, :7].astype(float)
        pair = data['pair'][:8]
    layout = replay['layout']
    n, length, count = truth.shape[:3]
    if (n, count) != (8, 5) or (length-1)*STRIDE != replay['steps']:
        raise ValueError('Expected eight synchronized five-body recordings')

    def series(poses):
        gap = _clearance(poses[..., :3], orient(poses), layout)*1000
        return dict(poses=poses.round(7).tolist(), gap=gap.round(3).tolist())

    worlds = []
    stride = HZ//5//STRIDE
    for i, sequence in enumerate(truth):
        events, repeat = contacts(pair[i])
        flags = np.zeros(length, int)
        flags[stride:-1:stride] = np.where(replay['valid'][i], 1, -1)
        methods = []
        for key in METHODS:
            prediction = replay['predictions'][key][i]
            xyz, angle = distance(prediction, sequence[1:])
            for name, values in [('xyz_mm', xyz), ('angle_deg', angle)]:
                expected = scores['methods'][key][name]['per_world'][i]
                np.testing.assert_allclose(values.mean(), expected, atol=1.e-4)
            poses = np.concatenate((replay['initial'][i, None, :, :7], prediction))
            item = series(poses)
            item.update(key=key, xyz=np.pad(xyz, ((1, 0), (0, 0))).round(4).tolist(),
                        angle=np.pad(angle, ((1, 0), (0, 0))).round(4).tolist())
            methods.append(item)
        worlds.append(dict(truth=series(sequence), models=methods, update=flags.tolist(),
                           contact=events, repeat=repeat))
    return dict(worlds=worlds, dt=STRIDE/HZ, cell=CELL, height=HEIGHT, floor=FLOOR,
                tiles=[c.round(8).tolist() for c in layout])


def viewer():
    """Reuse the spatial viewer and let the open-loop slot switch to raw restarts."""
    html = SPATIAL_TEMPLATE
    replacements = [
        ('Rotation after impact', 'Forecasts through contact'),
        ('V19 feedback', 'V22 feedback'), ('V21 open loop', 'V23 open loop'),
        ('V21 feedback', 'V24 feedback'), ('V21 &nbsp;', 'V24 &nbsp;'),
        ('S21FIVE', 'R23FIVE'),
        ('Follow local axes through tumbling and repeated collisions. Select a body to isolate its errors.',
         'Compare the recursive forecast with RGB-D feedback. Restart V23 to isolate the effect of the motion correction.'),
        ('V21 estimates angular momentum from the scanned inertia and measured spin, tests for support '
         'contact and damps motion under friction. The open-loop model receives no camera corrections.',
         'V24 uses swept contact estimates, angular momentum and a short free-flight prior. '
         'V23 runs from the prescribed initial state. Enable restarts to give it the same accepted '
         'measurements as V24, without correcting its predicted motion.'),
        ('<label><input type="checkbox" id="paths">',
         '<label><input type="checkbox" id="restart"> Restart V23 at 5 Hz</label>'
         '<label><input type="checkbox" id="paths">'),
        ("const end=d.worlds[0].truth.poses.length-1;",
         """const end=d.worlds[0].truth.poses.length-1;
const options=d.worlds.map(w=>[w.models[1],w.models.pop()]);"""),
        ("selected===1?'Open loop':'5 Hz RGB-D'",
         "selected===1&&!$('restart').checked?'Open loop':'5 Hz RGB-D'"),
        ("$('legend').innerHTML=names.map", "const legend=()=>$('legend').innerHTML=names.map"),
        ("window.addEventListener('resize',",
         """legend();
$('restart').onchange=()=>{
 const on=$('restart').checked;
 d.worlds.forEach((w,i)=>w.models[1]=options[i][Number(on)]);
 buttons[1].textContent=names[1]=on?'V23 restarted':'V23 open loop';
 selected=1;legend();draw(frame);
};
window.addEventListener('resize',"""),
    ]
    for source, target in replacements:
        if source not in html:
            raise ValueError(f'Unexpected spatial replay template near {source[:48]}')
        html = html.replace(source, target)
    return html


HTML = viewer()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    data = payload(root)
    text = HTML.replace('__DATA__', json.dumps(data, separators=(',', ':'), allow_nan=False))
    dest = root/'replay.html'
    dest.write_text(text, encoding='utf8', newline='\n')
    print(dest, dest.stat().st_size, 'bytes', len(data['worlds']), 'worlds')


if __name__ == '__main__':
    main()
