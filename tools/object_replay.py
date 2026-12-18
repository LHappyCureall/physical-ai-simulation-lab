"""Export a self-contained replay of test5 world zero from the published captures."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from object_lab.model import forecast, free_sensor, identify
from object_lab.observations import digest, observe
from object_lab.planner import load_models
from object_lab.visual_score import refreshed
from pose_lab.geometry import CELL, HEIGHT, HZ
from pose_lab.representation import STRIDE
from pose_lab.score import distance


def payload(root):
    data = root/'data'
    recording, camera = data/'test5.npz', data/'test5_camera.npz'
    report = json.loads((root/'scores/vision.json').read_text(encoding='utf8'))
    sha = digest(recording)
    if sha != report['source_sha256'] or digest(camera) != report['camera_sha256']:
        raise ValueError('Capture hashes differ from the published score')
    weights = load_models(root/'model/weights.npz')
    with np.load(recording, allow_pickle=False) as d:
        initial, force = d['state0'][:8], d['force'][:8]
        features = free_sensor(d['probe_state'][:8], d['probe_force'][:8])
    z = identify(features, weights, 5)
    # Match the scoring batch, then always display the first world.
    layout, _, _, updates = observe(camera, sha, force.shape[1])
    baseline = forecast(initial, force, layout, weights, z)[0]
    corrected = refreshed(initial, force, layout, weights, z, updates, 5)['inertial']
    with np.load(recording, allow_pickle=False) as d:
        truth = d['state'][0, ::STRIDE, :, :7].astype(float)
        pair = d['pair'][0]
    if truth.shape != (121, 5, 7):
        raise ValueError('Expected the twelve-second test5 recording')
    events = (pair > .001).reshape(len(truth)-1, -1).any(1)
    valid = np.isfinite(updates[0]).all((1, 2))
    ticks = np.zeros(len(truth), int)
    step = HZ//5//STRIDE
    ticks[step:-1:step] = np.where(valid, 1, -1)
    out = dict(dt=STRIDE/HZ, cell=CELL, height=HEIGHT, tiles=[c.round(8).tolist() for c in layout],
               impact=[False]+events.tolist(), update=ticks.tolist(),
               truth=truth.round(7).tolist(), models=[])
    for key, prediction in [('open', baseline), ('inertial_5hz', corrected)]:
        score = report['methods'][key]
        xyz, angle = distance(prediction[0], truth[1:])
        for name, values in [('xyz_mm', xyz), ('angle_deg', angle)]:
            np.testing.assert_allclose(values.mean(), score[name]['per_world'][0], atol=1.e-4)
        sequence = np.concatenate((initial[0, None, :, :7], prediction[0]))
        out['models'].append(dict(key=key, poses=sequence.round(7).tolist(),
                                  mm=[0]+xyz.mean(1).round(4).tolist(),
                                  deg=[0]+angle.mean(1).round(4).tolist(),
                                  mean=[float(xyz.mean()), float(angle.mean())]))
    return out


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Five-body replay · Physical AI Simulation Lab</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5ee;color:#182c30;font:15px/1.45 system-ui,sans-serif}
main{max-width:1230px;padding:28px 4% 32px;margin:auto}header,.bar,.row,nav{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{border-bottom:1px solid #c7cdc7;padding-bottom:14px}header,b,.mono,output{font:600 12px/1.5 ui-monospace,Consolas,monospace;letter-spacing:.055em}
header strong{color:#006a60}h1{margin:22px 0 4px;font-size:clamp(28px,3.7vw,45px);letter-spacing:-.045em;line-height:1.12}
p{margin:8px 0;color:#4c6061}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:18px 0}
figure{margin:0;background:white;border:1px solid #ced4cc;border-radius:10px;overflow:hidden}
figcaption,footer{padding:10px 13px;display:flex;justify-content:space-between;align-items:center;gap:4px;flex-wrap:wrap}
footer{font-size:13px;color:#506164}figure strong{font-size:16px}canvas{display:block;width:100%;height:auto}
output{font-size:14px;letter-spacing:0;font-variant-numeric:tabular-nums}#time{font-size:18px}
details,nav,.row{font-size:13px}button,select{color:inherit;border:1px solid #bac4bf;background:white;border-radius:6px;font:600 14px system-ui;padding:7px 11px;cursor:pointer}
button:hover,select:hover{background:#e1ede8}button:focus-visible,input:focus-visible{outline:3px solid #cb7c28}
#play{background:#0b625d;border-color:#0b625d;color:white;min-width:84px}input{accent-color:#076a60}
#slider{width:100%;margin:9px 0;cursor:pointer}#trace{height:115px;cursor:crosshair}nav{justify-content:flex-start}
.open{color:#ae492d}.cam{color:#006b62}.muted{color:#526669}strong{font-weight:650}
#controls{background:white;padding:13px 16px;border:1px solid #ced4cc;border-radius:10px}.row{margin:10px 0 0;color:#48605d}
details{border-top:1px solid #ced4cc;padding:12px 0;margin-top:18px}summary{cursor:pointer;font-weight:600}
@media(max-width:760px){.grid{gap:5px}figure strong,footer,output,figcaption b{font-size:11px}figcaption,footer{padding:6px}figcaption{min-height:58px}main{padding:12px 2.5%}#controls{padding:10px}.mono{font-size:11px}#time{font-size:15px}button,select{font-size:12px;padding:6px}}
</style></head><body><main>
<header><strong>PHYSICAL AI SIMULATION LAB</strong><span>ISAAC SIM &nbsp; / &nbsp; TEST5 &nbsp; / &nbsp; WORLD 00</span></header>
<div class="bar"><h1>Five bodies in motion</h1><label><input type="checkbox" checked id="trails"> Show recent paths</label></div>
<p>Compare the recorded motion with two predictions from the same starting state and force sequence.</p>
<div class="grid">
<figure><figcaption><strong>PhysX reference</strong><b>120 Hz</b></figcaption><canvas aria-label="Recorded state"></canvas><footer><span>Top view</span><span>10 cm grid</span></footer></figure>
<figure><figcaption><strong class="open">Open loop</strong><b>NO UPDATES</b></figcaption><canvas aria-label="Open loop forecast"></canvas><footer><output id="a"></output><span id="am"></span></footer></figure>
<figure><figcaption><strong class="cam">RGB-D feedback</strong><b>5 Hz</b></figcaption><canvas aria-label="Corrected forecast"></canvas><footer><output id="b"></output><span id="bm"></span></footer></figure>
</div>
<section id="controls" aria-label="Replay controls"><div class="bar"><nav>
<button id="play">Play</button><button id="prev" aria-label="Previous frame">−0.1 s</button><button id="next" aria-label="Next frame">+0.1 s</button>
<select id="rate" aria-label="Playback speed"><option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>
<button id="impact">Next contact</button></nav><output id="time"></output></div>
<input aria-label="Replay time" type="range" id="slider" min="0" max="120" value="0">
<div class="bar"><strong id="metric">Mean centroid error · mm</strong>
<nav><span class="open">━ Open loop</span><span class="cam">━ RGB-D feedback</span>
<select id="unit" aria-label="Error measure"><option value="mm">Position</option><option value="deg">Orientation</option></select></nav></div>
<canvas id="trace" aria-label="Error over twelve seconds"></canvas>
<div class="row"><span>▥ Shaded intervals show object contact</span><span id="accepted"></span><span id="status"></span></div>
</section>
<details><summary>How to read this replay</summary>
<p>The first held-out five-body world runs for 12 seconds. Each view samples the same instant every 100 ms. Colors identify objects. The display projects the scanned compound solids onto the XY plane using their full 3D orientations. Fine dashed outlines show the recorded locations in each prediction view.</p>
<p>Errors average the five centroid distances in 3D or quaternion rotation angles. Run means cover 120 forecast samples. Shading marks a pair impulse above 0.001 N·s in the preceding interval. Camera updates apply only to subsequent predictions. Rejected observations leave the forecast running.</p>
<p>Both forecasts use object features from a separate probe. RGB-D feedback also uses a short inertial rotation estimate. This page replays saved calculations locally. Use Space to play and the arrow keys to step.</p>
</details></main>
<script id="payload" type="application/json">__DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id), d=JSON.parse($('payload').textContent);
const series=[d.truth,...d.models.map(m=>m.poses)], panels=[...document.querySelectorAll('figure canvas')];
const colors=['#f5cf55','#ff7664','#79cf91','#c79ef8','#60b7fb'], lines=['#b04b33','#00746b'];
const end=d.truth.length-1, indices=d.impact.map((x,i)=>x?i:0).filter(Boolean);
let frame=0, timer=null;
const X=x=>300+700*x, Y=y=>300-700*y;
function faces(p,tiles){
 const [x,y,z,a,b,c,w]=p,R=[[1-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)],
 [2*(a*b+c*w),1-2*(a*a+c*c),2*(b*c-a*w)],[2*(a*c-b*w),2*(b*c+a*w),1-2*(a*a+b*b)]];
 const polys=[];
 for(const [u,v] of tiles){
  const pts=Array.from({length:8},(_,i)=>R.map((r,j)=>[x,y,z][j]+r[0]*(u+((i & 1) ? .5:-.5)*d.cell)+r[1]*(v+((i & 2) ? .5:-.5)*d.cell)+r[2]*((i & 4) ? .5:-.5)*d.height));
  for(let k=0;k<3;k++){
   const bit=R[2][k]>0?1<<k:0,s=1<<((k+1)%3),t=1<<((k+2)%3);
   const corners=[bit,bit+s,bit+s+t,bit+t].map(i=>pts[i]);
   polys.push({corners,z:corners.reduce((v,p)=>v+p[2],0)/4,shade:Math.abs(R[2][k])});
  }
 }
 return polys;
}
function paint(ctx,poses,ghost){
 const all=poses.flatMap((p,i)=>faces(p,d.tiles[i]).map(f=>({...f,i}))).sort((a,b)=>a.z-b.z);
 for(const f of all){
  ctx.beginPath();f.corners.forEach(([x,y],j)=>j?ctx.lineTo(X(x),Y(y)):ctx.moveTo(X(x),Y(y)));ctx.closePath();
  if(ghost){ctx.strokeStyle='#c5d8d987';ctx.lineWidth=1.6;ctx.stroke();continue}
  ctx.fillStyle=colors[f.i];ctx.fill();ctx.fillStyle='rgba(4,19,32,'+(.42*(1-f.shade))+')';ctx.fill();
  ctx.strokeStyle='#14283477';ctx.lineWidth=1;ctx.stroke();
 }
}
function panel(canvas,i){
 canvas.width=canvas.height=900;const ctx=canvas.getContext('2d');ctx.scale(1.5,1.5);
 ctx.fillStyle='#10262d';ctx.fillRect(0,0,600,600);
 ctx.fillStyle='#18343b';ctx.fillRect(34,34,532,532);
 for(let k=-3;k<=3;k++){
  let n=300+k*70;ctx.strokeStyle=k?'#29454c':'#41616a';ctx.lineWidth=1.2;ctx.beginPath();
  ctx.moveTo(n,34);ctx.lineTo(n,566);ctx.moveTo(34,n);ctx.lineTo(566,n);ctx.stroke();
 }
 ctx.strokeStyle='#678488';ctx.lineWidth=2;ctx.strokeRect(34,34,532,532);
 const data=series[i];if(i){ctx.setLineDash([5,5]);paint(ctx,d.truth[frame],true);ctx.setLineDash([])}
 if($('trails').checked)for(let j=0;j<5;j++)for(let f=Math.max(1,frame-8);f<=frame;f++){
  const a=data[f-1][j],b=data[f][j];ctx.globalAlpha=.75-(frame-f)*.085;ctx.strokeStyle=colors[j];ctx.lineWidth=3;
  ctx.beginPath();ctx.moveTo(X(a[0]),Y(a[1]));ctx.lineTo(X(b[0]),Y(b[1]));ctx.stroke();
 }
 ctx.globalAlpha=1;paint(ctx,data[frame],false);
}
function trace(){
 const canvas=$('trace'),w=canvas.clientWidth;canvas.width=w*2;canvas.height=230;
 const c=canvas.getContext('2d');c.scale(2,2);
 const series=d.models.map(m=>m[$('unit').value]),max=Math.ceil(Math.max(...series.flat())/20)*20;
 const x=i=>38+(w-58)*i/end,y=n=>91-77*n/max;
 c.fillStyle='#f3eada';for(const i of indices)c.fillRect(x(i-1),9,x(i)-x(i-1),82);
 c.font='11px system-ui';c.fillStyle='#607271';c.textAlign='right';
 for(const v of [0,max/2,max]){c.fillText(v,32,y(v)+3);c.fillRect(38,y(v),w-58,.4)}
 c.textAlign='center';for(let j=0;j<=end;j+=20)c.fillText(j/10+' s',x(j),110);
 c.strokeStyle='#526363';c.beginPath();c.moveTo(x(frame),5);c.lineTo(x(frame),94);c.stroke();
 series.forEach((values,i)=>{
  c.beginPath();values.forEach((v,j)=>j?c.lineTo(x(j),y(v)):c.moveTo(x(j),y(v)));
  c.strokeStyle=c.fillStyle=lines[i];c.lineWidth=2;c.stroke();
  c.beginPath();c.arc(x(frame),y(values[frame]),4,0,2*Math.PI);c.fill();
 });
}
function draw(n){
 frame=Math.min(end,Math.max(0,n));$('slider').value=frame;
 $('time').textContent=(frame*d.dt).toFixed(1)+' / 12.0 s';
 const mm=$('unit').value==='mm',unit=mm?' mm':'°';
 $('metric').textContent=mm?'Mean centroid error · mm':'Mean orientation error · degrees';
 d.models.forEach((m,i)=>{
  const k=i?'b':'a';$(k).textContent=m[$('unit').value][frame].toFixed(1)+unit;
  $(k+'m').textContent='Run mean '+m.mean[mm?0:1].toFixed(1)+unit;
 });
 $('status').textContent=(d.impact[frame]?'Contact':'No contact')+(d.update[frame]===1?' · Update accepted':d.update[frame]===-1?' · Update missed':'');
 panels.forEach(panel);trace();
}
function pause(){clearInterval(timer);timer=null;$('play').textContent=frame===end?'Replay':'Play'}
function seek(n){draw(n);pause()}
function toggle(){
 if(timer!==null){pause();return}
 if(frame===end)draw(0);
 $('play').textContent='Pause';
 timer=setInterval(()=>{draw(frame+1);if(frame===end)pause()},1000*d.dt/Number($('rate').value));
}
$('accepted').textContent=d.update.filter(v=>v===1).length+' / '+d.update.filter(Boolean).length+' camera updates accepted';
$('slider').oninput=e=>seek(+e.target.value);
$('play').onclick=toggle;$('prev').onclick=()=>seek(frame-1);$('next').onclick=()=>seek(frame+1);
$('impact').onclick=()=>seek(indices.find(v=>v>frame)||indices[0]||0);
$('unit').onchange=$('trails').onchange=()=>draw(frame);
$('rate').onchange=()=>{if(timer!==null){pause();toggle()}};
$('trace').onclick=e=>seek(Math.round(end*(e.offsetX-38)/($('trace').clientWidth-58)));
document.addEventListener('keydown',e=>{
 if(['INPUT','SELECT','BUTTON'].includes(e.target.tagName))return;
 if(e.code==='Space'){e.preventDefault();toggle()}
 if(e.key==='ArrowLeft')seek(frame-1);if(e.key==='ArrowRight')seek(frame+1);
});
window.addEventListener('resize',()=>draw(frame));draw(0);
</script></body></html>
"""


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    data = payload(root)
    text = HTML.replace('__DATA__', json.dumps(data, separators=(',', ':'), allow_nan=False))
    dest = root/'replay.html'
    dest.write_text(text, encoding='utf8', newline='\n')
    print(dest, dest.stat().st_size, 'bytes', [m['mean'] for m in data['models']])


if __name__ == '__main__':
    main()
