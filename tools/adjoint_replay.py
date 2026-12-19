"""Export all eight scored RGB-D arenas to one offline, interactive V29 replay."""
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
from adjoint_lab.vision import trajectories
from tools.spatial_replay import HTML as SPATIAL_TEMPLATE, contacts
from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from pose_lab.push import orient
from pose_lab.representation import STRIDE
from pose_lab.score import distance


METHODS = ('v27_raw_5hz', 'raw_5hz', 'feedback_5hz', 'v28_feedback_5hz', 'spin_5hz',
           'v27_raw_1hz', 'raw_1hz', 'feedback_1hz', 'v28_feedback_1hz', 'spin_1hz',
           'v27_open', 'open')


def payload(root, replay=None):
    src = root/'data'
    recording = src/'a29five.npz'
    if replay is None:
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
                           applied=replay['applied'][i].astype(int).tolist(),
                           speed=np.where(replay['valid'][i, :, None], replay['dv'][i], 0.).round(6).tolist(),
                           spin=np.where(replay['valid'][i, :, None], replay['change'][i], 0.).round(5).tolist()))
    return dict(worlds=worlds, dt=STRIDE/HZ, cell=CELL, height=HEIGHT, floor=FLOOR,
                tiles=[c.round(8).tolist() for c in layout])


def viewer():
    """Pair two checkpoints with the same restart rule and show the V29 gate."""
    html = SPATIAL_TEMPLATE
    replacements = [
        ('Rotation after impact', 'Velocity changes at impact'),
        ('V19 feedback', 'V27 restart'), ('V21 open loop', 'V29 restart'),
        ('V21 feedback', 'V29 gated'), ('V21 &nbsp;', 'V29 &nbsp;'),
        ('S21FIVE', 'A29FIVE'),
        ('Follow local axes through tumbling and repeated collisions. Select a body to isolate its errors.',
         'Compare the V27 and V29 models with identical restarts. The green trace tests V29 with velocity correction.'),
        ('Both feedback methods accept 5 Hz RGB-D updates. A measurement changes only later forecasts. '
         'V21 estimates angular momentum from the scanned inertia and measured spin, tests for support '
         'contact and damps motion under friction. The open-loop model receives no camera corrections.',
         'The red and blue traces use the same restart rule. Raw restarts use the measured pose '
         'and twist from each burst. Spin restarts use the V28 angular correction with both sets of '
         'weights. The open-loop option runs both from the prescribed initial state.</p>'
         '<p>The green trace always uses V29 with the gate enabled. An impulse update requires '
         'both spin and linear motion to change. Uncorroborated jumps retain the original velocity '
         'estimate. During flight, the model also checks the expected velocity change from gravity '
         'and commanded forces. The readout reports the mean correction magnitude for the selected '
         'bodies at the most recent accepted restart.</p>'
         '<p>A burst can affect only later samples. The 1 Hz setting takes every fifth scheduled '
         'burst. A rejected burst leaves each forecast running until the next accepted one.'),
        ('<nav><label><input type="checkbox" id="paths">',
         '<nav><label>RGB-D <select id="hz"><option value="5">5 Hz</option>'
         '<option value="1">1 Hz</option></select></label>'
         '<label>Compare <select id="rules"><option value="raw">Raw restarts</option>'
         '<option value="spin">V28 spin restarts</option><option value="open">Open loops</option></select></label>'
         '<label><input type="checkbox" id="paths">'),
        ('Select a metric to plot it below.</p>',
         'Select a metric to plot it below.</p><h2>V29 gated correction</h2>'
         '<output id="change"></output><p class="sub" id="last"></p>'),
        ('const end=d.worlds[0].truth.poses.length-1;',
         """const end=d.worlds[0].truth.poses.length-1;
const traces=d.worlds.map(w=>({all:w.models,flags:w.update}));
let hz=5;
function compare(){
 hz=Number($('hz').value);
 const start=hz===5?0:5, rule=$('rules').value;
 const ref=rule==='open'?10:start+(rule==='spin'?3:0);
 d.worlds.forEach((w,i)=>{
  const {all,flags}=traces[i];
  w.models=[all[ref],all[ref+1],all[start+2]];
  w.update=flags.map((flag,j)=>hz===5||j%10===0?flag:0);
 });
 buttons[0].textContent=names[0]=({raw:'V27 restart',spin:'V28 spin',open:'V27 open loop'})[rule];
 buttons[1].textContent=names[1]=({raw:'V29 restart',spin:'V29 + V28 spin',open:'V29 open loop'})[rule];
 legend();draw(frame);
}
function spin(){
 let j=frame-1;
 while(j>0&&world.update[j]!==1)j--;
 if(j<=0){
  $('change').textContent='Initial state';
  $('last').textContent='No camera update applied yet.';
  return;
 }
 const index=j/2-1;
 const take=row=>focus<0?row:[row[focus]];
 const sum=row=>take(row).reduce((a,b)=>a+b,0);
 const mean=row=>sum(row)/take(row).length;
 const v=mean(world.speed[index]), w=mean(world.spin[index]);
 $('change').textContent=v.toFixed(3)+' m/s · '+w.toFixed(3)+' rad/s';
 const gate=take(world.applied[index]);
 $('last').textContent='Restart at '+(j*d.dt).toFixed(1)+' s · impulse gate active for '+sum(world.applied[index])+'/'+gate.length;

}"""),
        ("selected===1?'Open loop':'5 Hz RGB-D'",
         "selected!==2&&$('rules').value==='open'?'Open loop':hz+' Hz RGB-D';spin()"),
        ("' RGB-D updates accepted'", "' scheduled bursts accepted'"),
        ("$('legend').innerHTML=names.map", "const legend=()=>$('legend').innerHTML=names.map"),
        ('for(let i=0;i<=end;i+=20)', 'for(let i=0;i<=end;i+=(w<540?40:20))'),
        ("window.addEventListener('resize',()=>draw(frame));draw(0);",
         """$('hz').onchange=$('rules').onchange=compare;
window.addEventListener('resize',()=>draw(frame));compare();"""),
    ]
    for source, target in replacements:
        if source not in html:
            raise ValueError(f'Unexpected spatial replay template near {source[:48]}')
        html = html.replace(source, target)
    return html


HTML = viewer()


def write(root, replay=None):
    root = Path(root)
    data = payload(root, replay)
    text = HTML.replace('__DATA__', json.dumps(data, separators=(',', ':'), allow_nan=False))
    dest = root/'replay.html'
    dest.write_text(text, encoding='utf8', newline='\n')
    print(dest, dest.stat().st_size, 'bytes', len(data['worlds']), 'worlds')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    write(parser.parse_args().root)
