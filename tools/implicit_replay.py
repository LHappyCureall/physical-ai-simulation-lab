"""Export all eight scored RGB-D arenas to one offline, interactive V26 replay."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from constrained_lab.vision import _clearance
from implicit_lab.vision import trajectories
from tools.spatial_replay import HTML as SPATIAL_TEMPLATE, contacts
from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from pose_lab.push import orient
from pose_lab.representation import STRIDE
from pose_lab.score import distance


METHODS = ('v24_feedback_5hz', 'open', 'feedback_5hz', 'raw_5hz', 'corrected_5hz', 'equal_5hz')


def payload(root):
    src = root/'data'
    recording = src/'i25five.npz'
    replay = trajectories(root)
    scores = json.loads((root/'scores/vision.json').read_text(encoding='utf8'))
    if replay['model_sha256'] != scores['model_sha256']:
        raise ValueError('Replay model differs from the scored checkpoint')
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
                           contact=events, repeat=repeat,
                           gain=replay['weights']['5hz'][i].round(5).tolist()))
    return dict(worlds=worlds, dt=STRIDE/HZ, cell=CELL, height=HEIGHT, floor=FLOOR,
                tiles=[c.round(8).tolist() for c in layout])


def viewer():
    """Reuse the spatial viewer and make each component of the blend inspectable."""
    html = SPATIAL_TEMPLATE
    replacements = [
        ('Rotation after impact', 'Learning when to trust each forecast'),
        ('V19 feedback', 'V24 feedback'), ('V21 open loop', 'V25 open loop'),
        ('V21 feedback', 'V26 feedback'), ('V21 &nbsp;', 'V26 &nbsp;'),
        ('S21FIVE', 'I25FIVE'),
        ('Follow local axes through tumbling and repeated collisions. Select a body to isolate its errors.',
         'Follow the position and rotation weights after each collision. Select a body or switch to a fixed blend.'),
        ('V21 estimates angular momentum from the scanned inertia and measured spin, tests for support '
         'contact and damps motion under friction. The open-loop model receives no camera corrections.',
         'V26 blends V24 with V25 after applying the same motion correction to both. Each body '
         'starts at equal weights. Separate position and rotation weights track the squared errors '
         'of both forecasts against earlier accepted camera measurements. A larger bar gives more '
         'weight to V25. The bars show relative trust for the selected body or the mean across all five.</p>'
         '<p>The blue trace can show V25 from the initial state, with raw camera restarts, or '
         'with restarts and motion correction. The green trace can use fixed 50% weights. After '
         'one second without an accepted burst, both blends use V24 alone until a new update. '
         'The raw restart trace uses the V23 forecast during such gaps.'),
        ('<nav><label><input type="checkbox" id="paths">',
         '<nav><label>V25 <select id="restart"><option value="0">Open loop</option>'
         '<option value="1">Restarted</option><option value="2">Corrected</option></select></label>'
         '<label><input type="checkbox" id="equal"> Fixed blend</label>'
         '<label><input type="checkbox" id="paths">'),
        ('Select a metric to plot it below.</p>',
         'Select a metric to plot it below.</p><h2>V25 weight in the blend</h2>'
         '<div id="trust"></div>'),
        ('</style>', '.trust{display:grid;grid-template-columns:55px 1fr 42px;gap:7px;'
         'align-items:center;margin:4px 0;font-size:12px}.trust output{text-align:right;font-size:12px}'
         '.trust div{height:7px;background:#e1e9eb;border-radius:8px;overflow:hidden}'
         '.trust span{display:block;height:100%;background:#007664}</style>'),
        ("const end=d.worlds[0].truth.poses.length-1;",
         """const end=d.worlds[0].truth.poses.length-1;
const options=d.worlds.map(w=>[w.models[1],w.models[3],w.models[4],w.models[2],w.models[5]]);
d.worlds.forEach(w=>w.models.length=3);
function trust(){
 const row=world.gain[Math.max(0,frame-1)], subset=focus<0?row:[row[focus]];
 $('trust').innerHTML=['Position','Rotation'].map((name,i)=>{
  const value=subset.reduce((total,x)=>total+x[i],0)/subset.length;
  const pct=Math.round(100*($('equal').checked&&value>0 ? .5 : value));
  return '<div class="trust">'+name+'<div><span style="width:'+pct+'%"></span></div><output>'+pct+'%</output></div>';
 }).join('');
}"""),
        ("selected===1?'Open loop':'5 Hz RGB-D'",
         "selected===1&&!Number($('restart').value)?'Open loop':'5 Hz RGB-D';trust()"),
        ("$('legend').innerHTML=names.map", "const legend=()=>$('legend').innerHTML=names.map"),
        ("window.addEventListener('resize',",
         """legend();
$('restart').onchange=()=>{
 const slot=Number($('restart').value);
 d.worlds.forEach((w,i)=>w.models[1]=options[i][slot]);
 buttons[1].textContent=names[1]=['V25 open loop','V25 restarted','V25 corrected'][slot];
 selected=1;legend();draw(frame);
};
$('equal').onchange=()=>{
 const fixed=$('equal').checked;
 d.worlds.forEach((w,i)=>w.models[2]=options[i][3+Number(fixed)]);
 buttons[2].textContent=names[2]=fixed?'Fixed blend':'V26 feedback';
 selected=2;legend();draw(frame);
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
