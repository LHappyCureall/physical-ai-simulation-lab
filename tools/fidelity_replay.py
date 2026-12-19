"""Export all eight scored RGB-D arenas to one offline, interactive V33 replay."""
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
from fidelity_lab.vision import trajectories
from tools.spatial_replay import HTML as SPATIAL_TEMPLATE, contacts
from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from pose_lab.push import orient
from pose_lab.representation import STRIDE
from pose_lab.score import distance


METHODS = ('v31_raw_5hz', 'raw_5hz', 'online_5hz', 'v31_feedback_5hz', 'feedback_5hz', 'ensemble_5hz',
           'v31_raw_1hz', 'raw_1hz', 'online_1hz', 'v31_feedback_1hz', 'feedback_1hz', 'ensemble_1hz',
           'v31_open', 'open')


def payload(root, replay=None):
    src = root/'data'
    recording = src/'f33five.npz'
    if replay is None:
        replay = trajectories(root)
    scores = json.loads((root/'scores/vision.json').read_text(encoding='utf8'))
    uncertainty = scores['uncertainty']
    if (replay['cal_sha'] != uncertainty['source_sha256']
            or replay['cal_camera_sha'] != uncertainty['camera_sha256']):
        raise ValueError('Calibration source differs from the published scores')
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
            if key in replay['upper']:
                upper = replay['upper'][key][i]
                fields = uncertainty['methods'][key]
                for j, (field, error) in enumerate((('xyz_mm', xyz), ('angle_deg', angle))):
                    expected = fields[field]['per_world_coverage'][i]
                    np.testing.assert_allclose((error <= upper[..., j]).mean(), expected, atol=1.e-6)
                # Preserve exact hit/miss decisions separately from rounded labels.
                hit = (np.stack((xyz, angle), axis=-1) <= upper).reshape(length-1, -1)
                item['covered'] = (hit@(1 << np.arange(2*count))).tolist()
                item['upper'] = upper.round(4).tolist()
            methods.append(item)
        worlds.append(dict(truth=series(sequence), models=methods, update=flags.tolist(),
                           contact=events, repeat=repeat))
    return dict(worlds=worlds, dt=STRIDE/HZ, cell=CELL, height=HEIGHT, floor=FLOOR,
                tiles=[c.round(8).tolist() for c in layout])


def viewer():
    """Pair checkpoints at the chosen camera rate and compare the online and mean traces."""
    html = SPATIAL_TEMPLATE
    replacements = [
        ('Rotation after impact', 'RGB-D forecasts with online bias correction'),
        ('V19 feedback', 'V31 gated'), ('V21 open loop', 'V33 gated'),
        ('V21 feedback', 'V33 online'), ('V21 &nbsp;', 'V33 &nbsp;'),
        ('S21FIVE', 'F33FIVE'),
        ('Follow local axes through tumbling and repeated collisions. Select a body to isolate its errors.',
         'Compare V31 and V33 with matched camera updates. Select a body to inspect its predicted error limits.'),
        ('Both feedback methods accept 5 Hz RGB-D updates. A measurement changes only later forecasts. '
         'V21 estimates angular momentum from the scanned inertia and measured spin, tests for support '
         'contact and damps motion under friction. The open-loop model receives no camera corrections.',
         'Red and blue show the two checkpoints. Each can run from the initial state, restart '
         'from measured pose and velocity, or restart with the V29 velocity gate. The gate checks '
         'for simultaneous translation and spin changes and compensates flight lag. Green shows '
         'V33 with online correction. Each completed interval updates an estimate of position '
         'and rotation bias using only earlier RGB-D residuals. Motion caps bound each correction. '
         'Large motions reset a body’s bias and lost tracks reset the whole scene. Select Ensemble '
         'to average both checkpoints with both restart rules without online correction.</p>'
         '<p>Each camera forecast has separate 90% target limits for position and rotation. The '
         'limits use model disagreement and motion since the previous restart. Multipliers were '
         'estimated from eight earlier S31FIVE worlds. They describe individual bodies at individual '
         'times. Correlated samples give no guarantee for a whole trajectory. With all bodies selected, '
         'the dashed line shows the mean of the five marginal limits. Open-loop and penetration traces '
         'have no calibrated limits.</p>'
         '<p>Each measurement can change only later predictions. The 1 Hz setting takes every fifth '
         'scheduled burst. A missed burst leaves the ongoing forecasts in place.'),
        ('<nav><label><input type="checkbox" id="paths">',
         '<nav><label>RGB-D <select id="hz"><option value="5">5 Hz</option>'
         '<option value="1">1 Hz</option></select></label>'
         '<label>Compare <select id="rules"><option value="gate">Gated restarts</option>'
         '<option value="raw">Raw restarts</option><option value="open">Open loops</option></select></label>'
         '<label><input type="checkbox" id="ensemble"> Ensemble</label>'
         '<label><input type="checkbox" id="limits" checked> Error limit</label>'
         '<label><input type="checkbox" id="paths">'),
        ('Select a metric to plot it below.</p>',
         'Select a metric to plot it below.</p><h2>90% target · per body</h2>'
         '<output id="change"></output><p class="sub" id="last"></p>'),
        ('const end=d.worlds[0].truth.poses.length-1;',
         """const end=d.worlds[0].truth.poses.length-1;
const traces=d.worlds.map(w=>({all:w.models,flags:w.update}));
let hz=5;
function compare(){
 hz=Number($('hz').value);
 const start=hz===5?0:6, rule=$('rules').value;
 const ref=rule==='open'?12:start+(rule==='gate'?3:0);
 d.worlds.forEach((w,i)=>{
  const {all,flags}=traces[i];
  w.models=[all[ref],all[ref+1],all[start+($('ensemble').checked?5:2)]];
  w.update=flags.map((flag,j)=>hz===5||j%10===0?flag:0);
 });
 buttons[0].textContent=names[0]=({raw:'V31 restart',gate:'V31 gated',open:'V31 open loop'})[rule];
 buttons[1].textContent=names[1]=({raw:'V33 restart',gate:'V33 gated',open:'V33 open loop'})[rule];
 buttons[2].textContent=names[2]=$('ensemble').checked?'Ensemble':'V33 online';
 legend();draw(frame);
}
function limits(){
 if(!model().upper||metric===2)return [];
 return [0,...model().upper.map(row=>focus<0?row.reduce((s,r)=>s+r[metric],0)/row.length:row[focus][metric])];
}
function inspect(){
 const values=limits();
 $('limits').disabled=!values.length;
 if(!values.length||frame===0){
  $('change').textContent=values.length?'Initial state':'No limit for this trace';
  $('last').textContent=values.length?'First target at 0.1 s.':'Select a camera model and position or rotation.';
  return;
 }
 const now=values[frame], unit=metric===0?' mm':'°';
 const row=model().upper[frame-1];
 const bits=model().covered[frame-1];
 const inside=row.map((_,i)=>Boolean(bits & (1<<(2*i+metric))));
 $('change').textContent=(focus<0?'Mean limit ':'Limit ')+now.toFixed(2)+unit;
 const detail=focus<0?inside.filter(Boolean).length+' / '+inside.length+' within limits':inside[focus]?'Within limit':'Above limit';
 $('last').textContent=detail+($('limits').checked?' · dashed line':'');
}"""),
        ("selected===1?'Open loop':'5 Hz RGB-D'",
         "selected!==2&&$('rules').value==='open'?'Open loop':hz+' Hz RGB-D';inspect()"),
        ("' RGB-D updates accepted'", "' scheduled bursts accepted'"),
        ('const peak=Math.max(...curves.flat())',
         """const bound=$('limits').checked?limits():[];
 const peak=Math.max(...curves.flat(),...bound)"""),
        ('for(const k of [...[0,1,2].filter',
         """if(bound.length){
  ctx.strokeStyle=colors[selected];ctx.lineWidth=1.8;ctx.setLineDash([5,4]);ctx.beginPath();
  for(let i=1;i<bound.length;i++)i===1?ctx.moveTo(x(i),y(bound[i])):ctx.lineTo(x(i),y(bound[i]));
  ctx.stroke();ctx.setLineDash([]);
 }
 for(const k of [...[0,1,2].filter"""),
        ("$('axes').onchange=", "$('limits').onchange=$('axes').onchange="),
        ("$('legend').innerHTML=names.map", "const legend=()=>$('legend').innerHTML=names.map"),
        ('for(let i=0;i<=end;i+=20)', 'for(let i=0;i<=end;i+=(w<540?40:20))'),
        ("window.addEventListener('resize',()=>draw(frame));draw(0);",
         """$('hz').onchange=$('rules').onchange=$('ensemble').onchange=compare;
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
