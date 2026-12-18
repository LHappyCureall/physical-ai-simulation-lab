"""Export all eight scored RGB-D arenas to one offline, interactive V19 replay."""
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
from constrained_lab.vision import _clearance, trajectories
from object_lab.model import free_sensor, identify
from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from pose_lab.push import orient
from pose_lab.representation import STRIDE
from pose_lab.score import distance


METHODS = ('v18_open', 'open', 'feedback_5hz')


def payload(root):
    src = root/'data'
    recording = src/'c19five.npz'
    scores = json.loads((root/'scores/vision.json').read_text(encoding='utf8'))
    w = load(root/'model/weights.npz')
    with np.load(recording, allow_pickle=False) as data:
        p = free_sensor(data['probe_state'][:8], data['probe_force'][:8])
    replay = trajectories(src, w, identify(p, w, 5))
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
        events = (pair[i] > .001).reshape(length-1, -1).any(1)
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
            item.update(key=key, mm=[0]+xyz.mean(1).round(4).tolist(),
                        deg=[0]+angle.mean(1).round(4).tolist(),
                        floor=np.maximum(0., -np.min(item['gap'], axis=1)).tolist())
            methods.append(item)
        worlds.append(dict(truth=series(sequence), models=methods, update=flags.tolist(),
                           contact=[False]+events.tolist()))
    return dict(worlds=worlds, dt=STRIDE/HZ, cell=CELL, height=HEIGHT, floor=FLOOR,
                tiles=[c.round(8).tolist() for c in layout])


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Contact and pose drift · Physical AI Simulation Lab</title>
<style>
*{box-sizing:border-box}
:root{--ink:#182f35;--mid:#526a6f;--border:#d5ddd8;--accent:#096b5a;--paper:#f4f5ef}
body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
main{max-width:1300px;margin:auto;padding:18px clamp(12px,3vw,40px)}
header,.row,nav,figcaption,.controls,label{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
header{font:600 12px/1.5 ui-monospace,monospace;letter-spacing:.08em;border-bottom:1px solid var(--border);padding-bottom:12px}
header strong{color:var(--accent)}
h1{font-size:clamp(26px,3vw,39px);line-height:1.1;letter-spacing:-.04em;margin:0}
p{margin:6px 0;color:var(--mid)}.intro{margin:17px 0 12px}nav{justify-content:flex-start;gap:6px}
button,select{border:1px solid #c2cfcb;background:white;color:var(--ink);border-radius:7px;font:600 13px/1.35 system-ui;padding:7px 11px;cursor:pointer}
button:hover,select:hover{background:#e6eee9}input{accent-color:var(--accent)}
:focus-visible{outline:3px solid #ce882d;outline-offset:2px}
nav button[aria-pressed=true],#play{background:var(--ink);border-color:var(--ink);color:white}
.grid{display:grid;grid-template-columns:1fr 1fr minmax(260px,.7fr);gap:14px;margin:14px 0}
figure,aside,.timeline{min-width:0;margin:0;background:white;border:1px solid var(--border);border-radius:12px;overflow:hidden}
figcaption{padding:11px 14px;font-weight:650;font-size:16px}
canvas{display:block;width:100%;height:auto}
output,.mono,td{font:600 13px/1.4 ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums}
figcaption span,.sub{font-size:12px;font-weight:500;color:var(--mid)}
aside{padding:14px}.minigrid{display:grid;align-items:center;grid-template-columns:1.35fr 1fr 1fr;text-align:right}
.minigrid>*:first-child{text-align:left}.metric{width:100%;padding:10px 6px;border:0;border-radius:6px;margin:3px 0}
.metric[aria-pressed=true]{color:var(--accent);background:#e1f1e9}
table{border-collapse:collapse;width:100%;text-align:right;font-size:13px}
th{font-weight:500;color:var(--mid);font-size:12px}td,th{padding:5px 2px}tr+tr{border-top:1px solid #edf0ed}
th:first-child,td:first-child{text-align:left}td:first-child{font:500 13px system-ui}
i{display:inline-block;width:10px;height:10px;margin-right:6px;border-radius:50%;vertical-align:middle}
.bad{color:#b63e2c;font-weight:700}h2{font-size:14px;font-weight:650;margin:10px 0 4px}
#time{font-size:17px}#play{min-width:80px}.timeline{padding:13px 16px}
#slider{width:100%;cursor:pointer;margin:9px 0}
#trace{height:116px;cursor:crosshair;touch-action:none}#legend{display:flex;gap:15px;flex-wrap:wrap;font-size:12px}
details{margin-top:14px;border-top:1px solid var(--border);padding:12px 0;font-size:13px}summary{cursor:pointer;font-weight:650}
@media(max-width:970px){.grid{grid-template-columns:1fr 1fr}aside{grid-column:1/-1;display:grid;grid-template-columns:1fr 1fr;gap:22px}}
@media(max-width:620px){.grid{gap:6px}aside{display:block}figcaption{font-size:13px;padding:7px;gap:3px}figcaption span{font-size:11px}
button,select{padding:7px;font-size:12px}.timeline{padding:10px}header{font-size:10px}nav{gap:5px}#legend{gap:8px}}
</style></head>
<body><main>
<header><strong>PHYSICAL AI SIMULATION LAB</strong><span>V19 &nbsp; / &nbsp; ISAAC SIM &nbsp; / &nbsp; C19FIVE</span></header>
<div class="row intro"><div><h1>Contact and pose drift</h1>
<p>Follow five bodies through collisions. Compare each forecast with the same PhysX recording.</p></div>
<label>World <select id="world"></select></label></div>
<div class="row"><nav id="methods" aria-label="Prediction method">
<button>V18 open loop</button><button>V19 open loop</button><button>V19 feedback</button></nav>
<nav><label><input type="checkbox" id="paths" checked> Trails</label>
<select id="view" aria-label="Viewing angle"><option value="0">Top view</option><option value="53">Oblique view</option></select></nav></div>
<div class="grid">
<figure><figcaption>PhysX reference <span>120 Hz simulation</span></figcaption><canvas id="ref" aria-label="Observed reference poses"></canvas></figure>
<figure><figcaption><strong id="model"></strong><span id="mode"></span></figcaption><canvas id="pred" aria-label="Selected model poses"></canvas></figure>
<aside><div>
<div class="minigrid sub"><span>Metric</span><span>Now</span><span>Run mean</span></div>
<div id="metrics"></div><p class="sub">Choose a metric to change the plot.</p></div>
<div><h2>Floor clearance · mm</h2>
<table><thead><tr><th>Body</th><th>PhysX</th><th>Forecast</th></tr></thead><tbody id="gaps"></tbody></table>
<p class="sub">Red rings mark forecasts more than 0.1 mm below the floor.</p></div></aside></div>
<section class="timeline"><div class="controls"><nav>
<button id="play">Play</button><button id="prev" aria-label="Previous sample">−0.1 s</button><button id="next" aria-label="Next sample">+0.1 s</button>
<select id="rate" aria-label="Playback rate"><option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>
<button id="impact">Next contact</button><button id="peak">Peak error</button></nav><output id="time"></output></div>
<input id="slider" type="range" aria-label="Sample time" min="0" value="0">
<div class="row"><strong id="metric"></strong><div id="legend"></div></div>
<canvas id="trace" aria-label="Error over the full recording"></canvas>
<div class="row sub"><span>Shaded bands show recorded contacts</span><span id="accepted"></span><span id="status"></span></div></section>
<details><summary>How the comparison works</summary>
<p>World 00 opens first. The selector includes all eight recorded camera worlds. Colors identify the scanned solids. The tabletop grid is 10 cm. Dashed outlines on the right show the reference poses at the same time.</p>
<p>V18 and V19 open loop start from the prescribed state and share force commands and object identification features. V19 includes a contact solver. Feedback adds 5 Hz RGB-D measurements and a confidence-weighted spin correction. A measurement can change only later predictions.</p>
<p>Position and rotation errors average all five bodies at each 100 ms sample. Floor penetration is the largest distance any predicted corner extends below the table. Means exclude the initial state. A contact marks a pair impulse above 0.001 N·s in the preceding interval.</p>
<p>This offline replay uses saved predictions. Press Space to play, use arrow keys to step, or drag on the plot to seek.</p>
</details></main>
<script id="payload" type="application/json">__DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id), d=JSON.parse($('payload').textContent);
const buttons=[...$('methods').querySelectorAll('button')], names=buttons.map(b=>b.textContent);
const palette=['#f8cb56','#f97365','#6ecf96','#cd92fc','#65b8ff'], colors=['#b44d2f','#4268a6','#007664'];
const units=['mm','deg','floor'],labels=['Position','Rotation','Penetration'],axis=['Centroid error · mm','Orientation error · degrees','Maximum floor penetration · mm'];
const end=d.worlds[0].truth.poses.length-1;
let world=d.worlds[0],selected=2,metric=0,frame=0,timer=null;
const model=()=>world.models[selected],samples=m=>m[units[metric]];
const format=(v,i)=>v.toFixed(i===2?2:1)+(i===1?'°':'');
$('world').innerHTML=d.worlds.map((_,i)=>'<option value="'+i+'">'+String(i).padStart(2,'0')+' / 08 worlds</option>').join('');
$('slider').max=end;
$('metrics').innerHTML=labels.map((label,i)=>'<button class="minigrid metric" id="metric'+i+'"><span>'+label+(i===1?' · °':' · mm')+'</span><output id="now'+i+'"></output><output id="mean'+i+'"></output></button>').join('');
$('legend').innerHTML=names.map((name,i)=>'<span><i style="background:'+colors[i]+'"></i>'+name+'</span>').join('');
function arena(canvas,sequence,forecast){
 canvas.width=canvas.height=880;
 const ctx=canvas.getContext('2d');ctx.scale(1.6,1.6);
 const rad=Number($('view').value)*Math.PI/180,C=Math.cos(rad),S=Math.sin(rad);
 const screen=([x,y,z])=>[275+620*x,275-620*(C*y+S*(z-d.floor-.07))];
 function path(points,closed=false){
  ctx.beginPath();points.forEach((p,j)=>j?ctx.lineTo(...screen(p)):ctx.moveTo(...screen(p)));
  if(closed)ctx.closePath();
 }
 ctx.fillStyle='#12282e';ctx.fillRect(0,0,550,550);
 path([[-.38,-.38,d.floor],[.38,-.38,d.floor],[.38,.38,d.floor],[-.38,.38,d.floor]],true);
 ctx.fillStyle='#1a383f';ctx.fill();ctx.strokeStyle='#759398';ctx.lineWidth=1.7;ctx.stroke();
 for(let i=-3;i<=3;i++){
  ctx.strokeStyle=i?'#2a4b51':'#486a70';ctx.lineWidth=1;
  path([[i/10,-.38,d.floor],[i/10,.38,d.floor]]);ctx.stroke();
  path([[-.38,i/10,d.floor],[.38,i/10,d.floor]]);ctx.stroke();
 }
 function solid(p,body){
  const [x,y,z,a,b,c,w]=p,R=[[1-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)],
    [2*(a*b+c*w),1-2*(a*a+c*c),2*(b*c-a*w)],[2*(a*c-b*w),2*(b*c+a*w),1-2*(a*a+b*b)]];
  const out=[];
  for(const [u,v] of d.tiles[body]){
   const points=Array.from({length:8},(_,i)=>R.map((r,j)=>[x,y,z][j]+r[0]*(u+((i&1) ? .5:-.5)*d.cell)+r[1]*(v+((i&2) ? .5:-.5)*d.cell)+r[2]*((i&4) ? .5:-.5)*d.height));
   for(let k=0;k<3;k++){
    const facing=C*R[2][k]-S*R[1][k],bit=facing>0?1<<k:0,r=1<<((k+1)%3),s=1<<((k+2)%3);
    const pts=[bit,bit+r,bit+r+s,bit+s].map(i=>points[i]);
    out.push({body,pts,depth:pts.reduce((v,p)=>v+C*p[2]-S*p[1],0),light:Math.abs(facing)});
   }
  }
  return out;
 }
 function paint(data,ghost){
  const faces=data.poses[frame].flatMap(solid).sort((a,b)=>a.depth-b.depth);
  for(const f of faces){
   path(f.pts,true);
   if(ghost){ctx.strokeStyle='#bee3df80';ctx.lineWidth=1.5;ctx.stroke();continue}
   ctx.fillStyle=palette[f.body];ctx.fill();ctx.fillStyle='rgba(4,23,39,'+(.43*(1-f.light))+')';ctx.fill();
   ctx.strokeStyle='#0d232749';ctx.lineWidth=1;ctx.stroke();
  }
 }
 if(forecast){ctx.setLineDash([5,4]);paint(world.truth,true);ctx.setLineDash([])}
 if($('paths').checked)for(let b=0;b<5;b++)for(let i=Math.max(1,frame-7);i<=frame;i++){
  ctx.globalAlpha=.74-.09*(frame-i);ctx.lineWidth=3;ctx.strokeStyle=palette[b];
  path([sequence.poses[i-1][b],sequence.poses[i][b]]);ctx.stroke();
 }
 ctx.globalAlpha=1;paint(sequence,false);
 if(forecast)sequence.gap[frame].forEach((g,b)=>{
  if(g<-.1){ctx.beginPath();ctx.arc(...screen(sequence.poses[frame][b]),43,0,2*Math.PI);ctx.strokeStyle='#ff9181';ctx.lineWidth=3;ctx.stroke()}
 });
}
function chart(){
 const canvas=$('trace'),w=canvas.clientWidth;
 canvas.width=2*w;canvas.height=232;
 const ctx=canvas.getContext('2d');ctx.scale(2,2);
 const curves=world.models.map(samples);
 const peak=Math.max(...curves.flat()),step=peak>50?20:peak>10?5:1;
 const max=Math.max(1,Math.ceil(peak/step)*step),x=i=>34+(w-52)*i/end,y=v=>91-78*v/max;
 ctx.fillStyle='#f4e9d9';
 world.contact.forEach((hit,i)=>{if(hit)ctx.fillRect(x(i-1),8,x(i)-x(i-1),83)});
 ctx.font='11px system-ui';ctx.fillStyle='#526a6f';ctx.textAlign='right';
 for(const v of [0,max/2,max]){ctx.fillText(v,29,y(v)+3);ctx.fillRect(34,y(v),w-52,.4)}
 ctx.textAlign='center';
 for(let i=0;i<=end;i+=20)ctx.fillText(Math.round(i*d.dt)+' s',x(i),110);
 ctx.fillStyle='#223e41';ctx.fillRect(x(frame),4,1,92);
 for(const k of [...[0,1,2].filter(k=>k!==selected),selected]){
  ctx.globalAlpha=k===selected?1:.57;ctx.lineWidth=k===selected?2.7:1.6;
  ctx.strokeStyle=ctx.fillStyle=colors[k];ctx.beginPath();
  curves[k].forEach((v,i)=>i?ctx.lineTo(x(i),y(v)):ctx.moveTo(x(i),y(v)));ctx.stroke();
  ctx.beginPath();ctx.arc(x(frame),y(curves[k][frame]),3.5,0,2*Math.PI);ctx.fill();
 }
}
function draw(n){
 frame=Math.max(0,Math.min(end,n));$('slider').value=frame;
 $('time').textContent=(frame*d.dt).toFixed(1)+' / '+(end*d.dt).toFixed(1)+' s';
 $('metric').textContent=axis[metric];
 buttons.forEach((b,i)=>b.setAttribute('aria-pressed',i===selected));
 $('model').textContent=names[selected];$('model').style.color=colors[selected];
 $('mode').textContent=selected===2?'5 Hz RGB-D':'No updates';
 $('accepted').textContent=world.update.filter(x=>x===1).length+' / '+world.update.filter(Boolean).length+' RGB-D updates accepted';
 $('status').textContent=(world.contact[frame]?'Contact':'No contact')+(world.update[frame]===1?' · RGB-D accepted':world.update[frame]===-1?' · RGB-D rejected':'');
 units.forEach((key,i)=>{
  const values=model()[key];$('metric'+i).setAttribute('aria-pressed',i===metric);
  $('now'+i).textContent=format(values[frame],i);
  $('mean'+i).textContent=format(values.slice(1).reduce((v,a)=>v+a,0)/end,i);
 });
 const cell=g=>'<td class="'+(g<-.1?'bad':'')+'">'+(Math.abs(g)<.05?0:g).toFixed(1)+'</td>';
 $('gaps').innerHTML=['Yellow','Red','Green','Purple','Blue'].map((body,i)=>'<tr><td><i style="background:'+palette[i]+'"></i>'+body+'</td>'+cell(world.truth.gap[frame][i])+cell(model().gap[frame][i])+'</tr>').join('');
 arena($('ref'),world.truth,false);arena($('pred'),model(),true);chart();
}
function pause(){clearInterval(timer);timer=null;$('play').textContent=frame===end?'Replay':'Play'}
function seek(n){draw(n);pause()}
function toggle(){
 if(timer!==null){pause();return}
 if(frame===end)draw(0);
 $('play').textContent='Pause';
 timer=setInterval(()=>{draw(frame+1);if(frame===end)pause()},1000*d.dt/Number($('rate').value));
}
buttons.forEach((b,i)=>b.onclick=()=>{selected=i;draw(frame)});
units.forEach((_,i)=>$('metric'+i).onclick=()=>{metric=i;draw(frame)});
$('world').onchange=e=>{world=d.worlds[+e.target.value];seek(frame)};
$('slider').oninput=e=>seek(+e.target.value);
$('play').onclick=toggle;$('prev').onclick=()=>seek(frame-1);$('next').onclick=()=>seek(frame+1);
$('impact').onclick=()=>{
 const list=world.contact.map((hit,i)=>hit?i:0).filter(Boolean);
 seek(list.find(i=>i>frame)||list[0]||0);
};
$('peak').onclick=()=>{const v=samples(model());seek(v.indexOf(Math.max(...v)))};
$('paths').onchange=$('view').onchange=()=>draw(frame);
$('rate').onchange=()=>{if(timer!==null){pause();toggle()}};
const scrub=e=>seek(Math.round(end*(e.offsetX-34)/($('trace').clientWidth-52)));
$('trace').onpointerdown=e=>{e.target.setPointerCapture(e.pointerId);scrub(e)};
$('trace').onpointermove=e=>{if(e.buttons===1)scrub(e)};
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
    print(dest, dest.stat().st_size, 'bytes', len(data['worlds']), 'worlds')


if __name__ == '__main__':
    main()
