"""Build the offline V15 pose replay from a directory of 10 Hz NPZ examples."""
import argparse
import json
from pathlib import Path

import numpy as np

from .geometry import CELL, CELLS, COLORS, FLOOR, HEIGHT
from .physx import HALF

FPS = 10


def _example(path):
    with np.load(path, allow_pickle=False) as archive:
        events = archive['events']
        if (events.ndim != 1 or len(events) < 2 or not np.isin(events, (0, 1)).all()):
            raise ValueError(f'Expected binary interval flags in {path.name}')
        case = dict(name=path.stem, events=events.astype(int).tolist())
        keys = ['truth', 'forecast', 'reset']
        if 'optical' in archive or 'updates' in archive:
            updates = archive['updates']
            t = np.arange(len(events))
            scheduled = (t > 0) & (t < len(events)-1) & (t % FPS == 0)
            if (updates.shape != events.shape or not np.isin(updates, (0, 1)).all()
                    or np.any(updates[~scheduled])):
                raise ValueError(f'Invalid RGB-D updates in {path.name}')
            case['updates'] = updates.astype(int).tolist()
            keys.append('optical')
        for key in keys:
            poses = archive[key].astype(float)
            if poses.shape != (len(events), len(CELLS), 7) or not np.isfinite(poses).all():
                raise ValueError(f'Invalid {key} poses in {path.name}')
            norm = np.linalg.norm(poses[..., 3:], axis=-1, keepdims=True)
            if np.any(norm < 1.e-8):
                raise ValueError(f'Degenerate {key} quaternion in {path.name}')
            poses[..., 3:] /= norm
            case[key] = poses.round(10).tolist()
    return case


def build_viewer(src, out):
    cases = [_example(p) for p in sorted(Path(src).glob('*.npz'))]
    if not cases:
        raise ValueError('Expected at least one pose example')
    cases.sort(key=lambda case: ('optical' not in case, len(case['events'])))
    data = dict(cases=cases, fps=FPS, cell=CELL, height=HEIGHT, floor=FLOOR, half=HALF,
                cells=[x.tolist() for x in CELLS], colors=COLORS.tolist())
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace('__POSE_DATA__', payload), encoding='utf8', newline='\n')
    print(f'Packaged {len(cases)} pose examples in {out.stat().st_size / 1e6:.2f} MB')


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tumbling in 3D · Physical AI Simulation Lab</title>
<style>
*{box-sizing:border-box}
[hidden]{display:none!important}
:root{--ink:#123936;--muted:#50655f;--paper:#f8f6ee;--line:#cad2c7;--sea:#006957;--rust:#a63c15;
  --mono:Consolas,"SFMono-Regular",monospace}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.4 "Segoe UI",Arial,sans-serif;
  font-variant-numeric:tabular-nums}
main{width:min(1280px,94%);margin:auto;padding-bottom:25px}
h1,h2,h3,p,figure{margin:0}
small,footer,p{color:var(--muted)}
a{color:var(--sea);text-underline-offset:3px}
header,.intro,nav,.group,figcaption,.viewbar,.toolbar,.clock,.row,.key,footer,.legend{
  display:flex;align-items:center;gap:9px}
header,.intro,nav,figcaption,.viewbar,.toolbar,.row,footer{justify-content:space-between}
header{height:52px;border-bottom:1px solid var(--line)}
header strong{font-size:17px;letter-spacing:-.045em}
header strong:before{content:"";width:17px;height:17px;display:inline-block;vertical-align:-2px;margin-right:9px;
  background:repeating-linear-gradient(120deg,var(--ink) 0 4px,transparent 4px 6px);border-radius:3px}
header a{font-weight:600;font-size:14px}
.intro{padding:14px 0 17px;gap:20px}
.intro p{max-width:440px;font-size:14px}
h1{font:normal clamp(37px,4.1vw,56px)/1.11 Georgia,serif;letter-spacing:-.05em}
em,.serial{color:var(--rust)}
h2{font-weight:650;font-size:18px;letter-spacing:-.03em}
.serial,.kicker,output,.lane,td,.clock small{font:600 13px/1.4 var(--mono)}
.serial,.kicker{text-transform:uppercase;letter-spacing:.08em;font-size:12px}
.kicker{color:var(--muted);font-size:11px}
nav{padding:12px 0 9px;border-top:1px solid var(--line);flex-wrap:wrap}
button,select,input{cursor:pointer;accent-color:var(--sea);color:inherit}
input{margin:0}
button,select{background:transparent;border:1px solid #acbcb4;border-radius:18px;
  min-height:34px;padding:4px 12px;font:600 14px "Segoe UI",Arial,sans-serif}
select{font:600 14px var(--mono);color:var(--rust)}
button:hover:not(:disabled),select:hover{background:#e6ece1}
button:disabled{opacity:.4;cursor:default}
:focus-visible{outline:3px solid #da6125;outline-offset:2px}
.round{padding:0;border-radius:50%;width:34px;font:19px/1 Arial,sans-serif}
.group{gap:6px;flex-wrap:wrap}
#mode button,#focus button,.key{display:inline-flex;align-items:center;gap:7px;font-size:13px}
button[aria-pressed=true],#play{color:white;background:var(--ink);border-color:var(--ink)}
button[aria-pressed=true]:hover:not(:disabled),#play:hover{background:var(--sea)}
.key:before,#mode button:before{content:"";display:inline-block;
  width:9px;height:9px;border-radius:50%;background:var(--tone,#b9efd3)}
[data-mode=forecast]{--tone:#a63c15}
[data-mode=forecast][aria-pressed=true]{--tone:#ffa880}
[data-mode=optical]{--tone:#007b69}
[data-mode=optical][aria-pressed=true]{--tone:#83ebcb}
[data-mode=reset]{--tone:#684a91}
[data-mode=reset][aria-pressed=true]{--tone:#d4b9fc}
#scene{max-width:min(49vw,275px)}
.deck{display:grid;grid-template-columns:minmax(0,3fr) minmax(300px,1fr);gap:22px}
section,figure,aside{min-width:0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}
figcaption{height:31px;gap:4px;margin-bottom:5px}
figcaption small{font:600 12px var(--mono)}
canvas{display:block;width:100%;height:auto;background:#0c3534;border-radius:12px;
  cursor:grab;touch-action:none;user-select:none}
canvas:active{cursor:grabbing}
.viewbar{flex-wrap:wrap;gap:7px 12px;margin:11px 0 6px}
.viewbar button{font-size:13px;min-height:31px;padding:3px 11px}
.viewbar label{display:inline-flex;gap:5px;align-items:center;cursor:pointer;font-size:13px}
#focus button{padding:3px 12px}
.glyph{display:inline-block;width:16px;height:16px;vertical-align:middle}
#explain,.note{font-size:13px}
#explain{min-height:2.8em}
.timeline{border-top:1px solid var(--line);padding-top:12px;margin-top:9px}
.toolbar{flex-wrap:wrap;margin-bottom:8px}
#play{min-width:80px}
#speed{color:var(--ink);font-size:13px;padding:3px 7px}
output{color:var(--rust);font-size:16px}
.ruler{display:grid;grid-template-columns:154px 1fr;align-items:center;column-gap:16px;padding-right:12px}
#scrub{width:calc(100% + 16px);margin:0 -8px;height:25px}
.lane{display:flex;justify-content:space-between;gap:4px;align-items:center;min-height:24px;
  font-size:12px;border:0;padding:2px 5px 2px 0;border-radius:4px}
.lane b{color:var(--muted);font-size:11px}
.lane span{display:flex;align-items:center;gap:5px}
.lane span:before{content:"";width:8px;height:8px;border-radius:2px;background:var(--tone)}
.track{width:100%;height:23px;display:block;cursor:crosshair;overflow:visible}
#ticks{display:flex;justify-content:space-between;color:var(--muted);font:11px var(--mono);padding-top:3px}
#ticks span{width:0;display:flex;justify-content:center;white-space:nowrap}
.note{padding-top:9px}
aside{border-left:1px solid var(--line);padding-left:21px}
.reading{font:normal 33px Georgia,serif;color:var(--rust);letter-spacing:-.05em}
.reading small{color:inherit;font:normal 18px Georgia,serif;letter-spacing:0}
.plot{display:block;width:100%;height:auto;cursor:crosshair;overflow:visible;margin:0 0 8px}
.legend{gap:15px;flex-wrap:wrap;margin-top:8px}
table{border-collapse:collapse;width:100%;text-align:right;margin-top:6px}
th{font-size:12px;color:var(--muted);font-weight:600}
td,th{padding:7px 0;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
td .glyph{margin-right:7px}
tr.active{background:#e1ebe1}
#detail{padding-top:14px}
footer{border-top:1px solid var(--line);margin-top:18px;padding-top:12px;font-size:13px;
  align-items:flex-start;gap:28px}
footer p{flex:1}
footer strong{color:var(--ink)}
@media(max-width:1080px){
  .intro p{max-width:340px}
  .deck{grid-template-columns:minmax(0,1fr)}
  aside{border-left:0;padding:14px 0 0;border-top:1px solid var(--line);
    display:grid;grid-template-columns:1fr 1fr;gap:22px}
  #detail{padding-top:0}
  .plot{max-height:146px}
}
@media(max-width:780px){
  .intro{display:block;padding:12px 0}
  .intro p{max-width:none;padding-top:7px}
  .serial{font-size:11px}
  .pair{gap:8px}
  figcaption small{display:none}
  figcaption{margin-bottom:3px}
  nav{gap:8px;padding:10px 0 6px}
  #mode button{font-size:12px;padding:4px 10px}
  aside{gap:14px}
  footer{flex-direction:column;gap:6px}
}
@media(max-width:640px){
  header strong{font-size:15px}
  header a{font-size:12px}
  .intro p,#explain,.note{font-size:12px}
  aside{grid-template-columns:1fr}
  .ruler{grid-template-columns:112px 1fr;column-gap:10px}
  .lane{font-size:11px}
  .lane span{gap:3px}
  .lane span:before{width:5px;height:6px}
  h2{font-size:16px}
  #ticks span:nth-child(even){display:none}
  .clock small,#count{display:none}
  #play{min-width:65px;padding:4px 8px}
  canvas{border-radius:8px}
  .plot{max-height:none}
  #mode,#focus{width:100%;gap:4px;flex-wrap:nowrap}
  #mode button,#focus button{font-size:12px;flex:1;padding:5px 4px;justify-content:center;white-space:nowrap}
  #mode .kicker,#focus .kicker{display:none}
  #mode button:before{display:none}
  #focus button:first-of-type{flex:1.5}
  .viewbar{margin-top:9px}
  #explain{min-height:0}
}
@media(max-width:379px){
  .clock output{font-size:13px}
  .toolbar{gap:3px}
  .toolbar .group{gap:3px}
}
</style>
</head>
<body>
<main>
<header>
  <strong>Physical AI Simulation Lab</strong>
  <a href="https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/POSE.md"
     target="_blank" rel="noopener">Methods ↗</a>
</header>
<div class="intro">
  <div>
    <div class="serial">V15 / 3D rigid body motion</div>
    <h1>Three shapes <em>in flight</em></h1>
  </div>
  <p>Can the model predict where each object lands and how it turns? Drag either view to orbit both scenes. Select a shape to inspect its orientation up close.</p>
</div>
<nav aria-label="Replay settings">
  <div class="group">
    <label for="scene" class="kicker">Example</label>
    <button class="round" id="prev" aria-label="Previous example">‹</button>
    <select id="scene"></select>
    <button class="round" id="next" aria-label="Next example">›</button>
    <small id="count"></small>
  </div>
  <div class="group" id="mode" role="group" aria-label="Forecast model">
    <span class="kicker">Forecast</span>
    <button data-mode="forecast" aria-pressed="true">Open loop</button>
    <button data-mode="optical" aria-pressed="false">Tagged RGB-D</button>
    <button data-mode="reset" aria-pressed="false">Exact state</button>
  </div>
</nav>
<div class="deck">
<section aria-label="Synchronized pose replay">
  <div class="pair">
    <figure>
      <figcaption><h2>Isaac Sim</h2><small>Recorded poses</small></figcaption>
      <canvas width="1000" height="810" id="truth" tabindex="0" aria-label="Measured poses. Drag or use arrow keys to orbit."></canvas>
    </figure>
    <figure>
      <figcaption><h2 id="forecast"></h2><small>Predicted poses</small></figcaption>
      <canvas width="1000" height="810" id="prediction" tabindex="0" aria-label="Predicted poses. Drag or use arrow keys to orbit."></canvas>
    </figure>
  </div>
  <div class="viewbar">
    <div class="group" id="focus" role="group" aria-label="View the arena or center one object">
      <span class="kicker">Inspect</span>
      <button data-focus="-1" aria-pressed="true">Arena</button>
    </div>
    <div class="group">
      <button id="top">Top view</button>
      <button id="home">Reset view</button>
      <label><input type="checkbox" id="trails" checked>Trails</label>
    </div>
  </div>
  <p id="explain"></p>
  <div class="timeline">
    <div class="toolbar">
      <div class="group">
        <button id="play">▶ Play</button>
        <button class="round" id="back" aria-label="Previous frame">‹</button>
        <button class="round" id="step" aria-label="Next frame">›</button>
        <select id="speed" aria-label="Playback speed">
          <option value="0.25">¼×</option><option value="0.5" selected>½×</option>
          <option value="1">1×</option><option value="2">2×</option>
        </select>
      </div>
      <div class="clock"><output id="time" for="scrub"></output><small id="duration"></small></div>
    </div>
    <div class="ruler">
      <span class="kicker">Jump to next</span>
      <input type="range" id="scrub" min="0" max="60" value="0" step="1" aria-label="Replay frame">
    </div>
    <div class="ruler" id="events"></div>
    <div class="ruler"><div></div><div id="ticks"></div></div>
    <p class="note">Use a track label to jump to the next marked frame. Contact marks cover the preceding 100 ms interval. Floor and wall contacts are excluded.</p>
  </div>
</section>
<aside aria-label="Position and orientation errors">
  <div>
    <div class="row">
      <h2>Position error</h2>
      <div class="reading"><span id="position"></span> <small>mm</small></div>
    </div>
    <svg class="plot" id="posChart" viewBox="0 0 300 118" role="img" aria-label="Center error in millimeters" preserveAspectRatio="none"></svg>
    <div class="row">
      <h2>Rotation error</h2>
      <div class="reading"><span id="angle"></span><small>°</small></div>
    </div>
    <svg class="plot" id="rotChart" viewBox="0 0 300 118" role="img" aria-label="Angular error in degrees" preserveAspectRatio="none"></svg>
    <div class="legend">
      <span class="key" style="--tone:#a63c15">Open loop</span>
      <span id="opticalKey" class="key" style="--tone:#007b69">Tagged RGB-D</span>
      <span class="key" style="--tone:#684a91">Exact state</span>
    </div>
    <p id="scope" class="note"></p>
  </div>
  <div id="detail">
    <h2>This frame</h2>
    <table aria-label="Per-object errors">
      <thead><tr><th>Shape</th><th>Position</th><th>Rotation</th></tr></thead>
      <tbody id="scores"></tbody>
    </table>
    <p class="note">Position measures the 3D distance between centers. Rotation measures the shortest turn from the predicted orientation to the recorded one.</p>
  </div>
</aside>
</div>
<footer>
  <p><strong>Reading the view.</strong> These solid models use recorded and predicted poses at 10 Hz. A white dot on each shape marks the positive local Z face. The floor spans 760 mm per side.</p>
  <p><strong>Reading the comparison.</strong> The tagged examples estimate pose from artificial surface colors and depth. Exact state uses simulator measurements. Both attempt updates once per second, after scoring.</p>
</footer>
</main>
<script type="application/json" id="data">__POSE_DATA__</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
const {cases,fps,cell,height,floor,half,cells,colors}=JSON.parse(el("data").textContent);
const names=["L","T","P"];
const tones={forecast:"#a63c15",optical:"#007b69",reset:"#684a91"};
const labels={forecast:"Open loop",optical:"Tagged RGB-D",reset:"Exact state"};
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const mean=v=>v.reduce((a,b)=>a+b)/v.length;
const fixed=v=>v.toFixed(2);
const dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0);
const add=(a,b)=>a.map((x,i)=>x+b[i]);
const mul=(v,s)=>v.map(x=>x*s);
const palette=colors.map(c=>c.map(v=>Math.round(42+213*Math.sqrt(v))));
const paint=(i,f=1,alpha=1)=>"rgba("+palette[i].map(c=>Math.min(255,Math.round(c*f))).join(",")+","+alpha+")";
const svgLine=(x,y,u,v,c,w=1)=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'"/>';
const W=1000,H=810,PI=Math.PI,homeYaw=.53,homePitch=.73;
let yaw=homeYaw,pitch=homePitch,focusId=-1,mode="optical",frame=0,last,item,playback=0,errors,curves,modes,scheduled;
function glyph(i){
  const x0=Math.min(...cells[i].map(v=>v[0])), y1=Math.max(...cells[i].map(v=>v[1]));
  return '<svg class="glyph" aria-hidden="true" viewBox="-.1 -.1 3.2 3.2">'+
    cells[i].map(([x,y])=>'<rect width="1" height="1" x="'+Math.round((x-x0)/cell)+'" y="'+
      Math.round((y1-y)/cell)+'" fill="'+paint(i)+'" stroke="#153832" stroke-width=".055"/>').join("")+"</svg>";
}
function basis([X,Y,Z,x,y,z,w]){
  const s=2/(x*x+y*y+z*z+w*w);
  return [[1-s*(y*y+z*z),s*(x*y+w*z),s*(x*z-w*y)],
          [s*(x*y-w*z),1-s*(x*x+z*z),s*(y*z+w*x)],
          [s*(x*z+w*y),s*(y*z-w*x),1-s*(x*x+y*y)]];
}
function rotate(p,axes){
  return p.reduce((sum,c,i)=>add(sum,mul(axes[i],c)),[0,0,0]);
}
// Build only exposed faces. Adjacent cells share no internal drawing surface.
function geometry(cells){
  const faces=[];
  cells.forEach(([x,y],j)=>{
    for(let axis=0;axis<3;axis++) for(const sign of [-1,1]){
      const normal=[0,0,0];normal[axis]=sign;
      if(axis!==2 && cells.some(([u,v])=>
        Math.hypot(u-x-normal[0]*cell,v-y-normal[1]*cell)<1e-8))continue;
      const dims=[cell,cell,height],center=add([x,y,0],mul(normal,dims[axis]/2));
      const points=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([a,b])=>{
        const p=center.slice(),i=(axis+1)%3,k=(axis+2)%3;
        p[i]+=dims[i]*a/2;p[k]+=dims[k]*b/2;return p;
      });
      const mark=[];
      if(!j && axis===2 && sign>0){
        for(let t=0;t<20;t++){
          const a=t*PI/10;
          mark.push(add(center,[cell*.17*Math.cos(a),cell*.17*Math.sin(a),0]));
        }
      }
      faces.push({normal,center,points,mark});
    }
  });
  return faces;
}
const shapes=cells.map(geometry);

function camera(){
  // Identical orthographic scale across both panels and all frames of a case.
  const c=Math.cos(yaw),s=Math.sin(yaw),p=Math.cos(pitch),q=Math.sin(pitch);
  const right=[c,s,0],up=[-s*q,c*q,p],front=[s*p,-c*p,q];
  const edge=half*(Math.abs(c)+Math.abs(s));
  let xMax=edge+.03,lo=-edge*q-.045,hi=edge*q+.03;
  if(focusId<0)for(const key of ["truth",...modes]){
    for(const row of item[key])for(const [x,y,z] of row){
      const v=[x,y,z-floor];
      xMax=Math.max(xMax,Math.abs(dot(v,right))+.068);
      hi=Math.max(hi,dot(v,up)+.068);
      lo=Math.min(lo,dot(v,up)-.068);
    }
  }
  const zoom=focusId<0?Math.min(W/(2*xMax),H/(hi-lo)):H/.148;
  const y0=H/2+(focusId<0?zoom*(lo+hi)/2:0);
  return {front,right,up,zoom,project:v=>[W/2+zoom*dot(v,right),y0-zoom*dot(v,up),dot(v,front)]};
}
function draw(id,key,cam){
  const ctx=el(id).getContext("2d"), {front,project,zoom}=cam;
  const poses=item[key][frame];
  const bg=ctx.createRadialGradient(450,360,10,470,380,700);
  bg.addColorStop(0,"#245650");bg.addColorStop(1,"#082728");
  ctx.fillStyle=bg;ctx.fillRect(0,0,W,H);
  ctx.lineCap="round";ctx.lineJoin="round";
  function line(a,b,stroke,lw=2){
    ctx.strokeStyle=stroke;ctx.lineWidth=lw;
    ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();
  }
  function polygon(path,fill,stroke,lw=1){
    ctx.beginPath();path.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));
    ctx.closePath();ctx.fillStyle=fill;ctx.fill();
    if(stroke){ctx.lineWidth=lw;ctx.strokeStyle=stroke;ctx.stroke()}
  }
  const centered=focusId>=0;
  if(!centered){
    const corners=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([x,y])=>project([x*half,y*half,0]));
    polygon(corners.map(([x,y])=>[x,y+17]),"#091f22","#59938b88",2);
    const surface=ctx.createLinearGradient(0,50,W,H);
    surface.addColorStop(0,"#39756dcc");surface.addColorStop(1,"#1d4746d9");
    polygon(corners,surface,"#86b9ac",3);
    for(let i=-7;i<=7;i++){
      const stroke=i?"#dcfff426":"#dcfff45e";
      line(project([i*.05,-half,0]),project([i*.05,half,0]),stroke,1.6);
      line(project([-half,i*.05,0]),project([half,i*.05,0]),stroke,1.6);
    }
    // A soft orthographic footprint and height line locate each airborne body.
    poses.forEach(([x,y,z],i)=>{
      const [u,v]=project([x,y,0]),h=Math.max(0,z-floor-height/2);
      ctx.save();ctx.translate(u,v);ctx.scale(1,Math.sin(pitch));
      const r=zoom*(.068+h*.24);
      const shade=ctx.createRadialGradient(0,0,0,0,0,r);
      shade.addColorStop(0,"rgba(0,16,22,"+(.68/(1+8*h))+")");
      shade.addColorStop(1,"rgba(0,16,22,0)");
      ctx.fillStyle=shade;ctx.fillRect(-r,-r,2*r,2*r);ctx.restore();
      if(h>.02){
        ctx.setLineDash([4,7]);line([u,v],project([x,y,z-floor]),paint(i,1.2,.77),3);
        ctx.setLineDash([]);ctx.fillStyle=paint(i,1.15);ctx.beginPath();
        ctx.ellipse(u,v,7,7*Math.sin(pitch),0,0,2*PI);ctx.fill();
      }
    });
    if(el("trails").checked)poses.forEach((_,i)=>{
      const applied=key==="reset"?scheduled:key==="optical"?item.updates:null;
      const first=applied?applied.slice(0,frame).findLastIndex(Boolean)+1:0;
      const point=t=>{const [x,y,z]=item[key][t][i];return project([x,y,z-floor])};
      for(let t=Math.max(first+1,frame-4);t<=frame;t++){
        const fade=(6+t-frame)/6;
        line(point(t-1),point(t),paint(i,1.12,.67*fade),3+3*fade);
      }
    });
  }else{
    ctx.strokeStyle="#d4fcea28";ctx.lineWidth=1.6;
    for(const r of [215,345]){ctx.beginPath();ctx.arc(W/2,H/2,r,0,PI*2);ctx.stroke()}
    line([W/2,36],[W/2,H-36],"#d4fcea20");line([100,H/2],[W-100,H/2],"#d4fcea20");
  }
  const faces=[];
  poses.forEach((pose,i)=>{
    if(centered && i!==focusId)return;
    const axes=basis(pose), origin=centered?[0,0,0]:[pose[0],pose[1],pose[2]-floor];
    const vertex=v=>project(add(origin,rotate(v,axes)));
    for(const face of shapes[i]){
      const n=rotate(face.normal,axes);
      if(dot(n,front)<=1e-7)continue;
      const light=.68+.4*Math.max(0,dot(n,[-.32,-.44,.84]))+.08*dot(n,front);
      faces.push({z:vertex(face.center)[2],points:face.points.map(vertex),dot:face.mark.map(vertex),i,light});
    }
  });
  faces.sort((a,b)=>a.z-b.z);
  for(const face of faces){
    const {points,dot:mark,i,light}=face;
    const [u,v]=points[0],[x,y]=points[2];
    const fill=ctx.createLinearGradient(u,v,x,y);
    fill.addColorStop(0,paint(i,light+.04));fill.addColorStop(1,paint(i,light-.04));
    polygon(points,fill,paint(i,light*.69),centered?3:1.7);
    line(points[0],points[1],"#fff4d16e",centered?3.4:1.8);
    if(mark.length)polygon(mark,"#fffce7","#132b3070",1.4);
  }
  // Orientation key tracks the camera, including the exactly overhead view.
  ctx.font="600 22px Consolas,monospace";ctx.textAlign="center";ctx.textBaseline="middle";
  for(const [i,label] of ["X","Y","Z"].entries()){
    const x=cam.right[i],y=-cam.up[i];
    if(Math.hypot(x,y)<.18)continue;
    const tone=["#ffbd9e","#92e4c2","#b7cffc"][i],u=90,v=H-87;
    line([u,v],[u+48*x,v+48*y],tone,4);
    ctx.fillStyle=tone;ctx.fillText(label,u+68*x,v+68*y);
  }
}
function drawPair(){
  const cam=camera();
  draw("truth","truth",cam);draw("prediction",mode,cam);
}
function orbit(a,b){
  yaw=a;pitch=clamp(b,.17,PI/2);drawPair();
}
for(const canvas of document.querySelectorAll("canvas")){
  let drag=null;
  canvas.onpointerdown=e=>{
    if(e.button!==0)return;
    canvas.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,a:yaw,b:pitch};
  };
  canvas.onpointermove=e=>{
    if(drag)orbit(drag.a+(e.clientX-drag.x)*4/canvas.clientWidth,drag.b+(e.clientY-drag.y)*2/canvas.clientHeight);
  };
  canvas.onlostpointercapture=()=>{drag=null};
  canvas.onkeydown=e=>{
    const d={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[e.key];
    if(d){e.preventDefault();orbit(yaw+d[0],pitch+d[1])}
  };
}
function difference(a,b){
  const d=Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])*1000;
  const q=a.slice(3),r=b.slice(3);
  const cosine=Math.abs(dot(q,r))/(Math.hypot(...q)*Math.hypot(...r));
  return [d,2*Math.acos(clamp(cosine,0,1))*180/PI];
}
function clickedFrame(e){
  const box=e.currentTarget.getBoundingClientRect();
  return Math.round((e.clientX-box.left)*last/box.width);
}
function chart(id,index){
  const peak=Math.max(...modes.flatMap(k=>curves[k][index]));
  const step=index?30:peak>300?100:peak>60?25:5;
  const cap=Math.max(step,Math.ceil(peak/step)*step);
  const Y=v=>94-v/cap*76;
  let svg='<g font-family="Consolas,monospace" font-size="11" fill="#50655f">'+
    '<text x="0" y="11">'+cap+(index?"°":" mm")+"</text>";
  for(let i=0;i<5;i++)svg+=svgLine(0,18+i*19,300,18+i*19,"#ccd3ca",.8);
  for(let i=0;i<=last;i+=fps*Math.ceil(last/(6*fps))){
    const anchor=i===0?"start":i===last?"end":"middle";
    svg+='<text x="'+(300*i/last)+'" y="112" text-anchor="'+anchor+'">'+i/fps+'s</text>';
  }
  for(const k of [...modes.filter(k=>k!==mode),mode]){
    const points=curves[k][index].map((v,t)=>(300*t/last).toFixed(3)+","+Y(v).toFixed(3)).join(" ");
    svg+='<polyline fill="none" stroke="'+tones[k]+'" stroke-linejoin="round" '+
      (k==="reset"?'stroke-dasharray="4 2" ':'')+
      'stroke-width="'+(mode===k?2.4:1.35)+'" opacity="'+(mode===k?1:.65)+'" points="'+points+'"/>';
  }
  svg+='<g class="hair">'+svgLine(0,15,0,98,"#123936")+
    '<circle cx="0" cy="0" id="dot'+index+'" data-cap="'+cap+'" r="4" fill="'+tones[mode]+'" stroke="white" stroke-width="1.5"/></g></g>';
  el(id).innerHTML=svg;el(id).onclick=e=>jump(clickedFrame(e));
}
function buildEvents(){
  const lanes=[["Pair contact","#b4491b",item.events]];
  if(mode==="reset")lanes.push(["Exact state",tones.reset,scheduled]);
  if(mode==="optical"){
    lanes.push(["RGB-D update",tones.optical,item.updates]);
    const skipped=scheduled.map((due,t)=>due && !item.updates[t]);
    if(skipped.some(Boolean))lanes.push(["Skipped","#983d68",skipped]);
  }
  el("events").replaceChildren();
  for(const [label,tone,flags] of lanes){
    const marks=flags.flatMap((yes,k)=>yes?[k]:[]);
    const button=document.createElement("button");
    button.className="lane";button.style.setProperty("--tone",tone);
    button.innerHTML="<span>"+label+"</span><b>"+marks.length+" ›</b>";
    button.disabled=!marks.length;
    button.title="Jump to the next mark";
    button.onclick=()=>jump(marks.find(t=>t>frame)??marks[0]);
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.classList.add("track");
    svg.setAttribute("viewBox","0 0 300 24");svg.setAttribute("preserveAspectRatio","none");
    const w=flags===item.events?300/last:1.5;
    svg.innerHTML='<rect y="4" width="300" height="16" fill="#e4e9df" rx="2"/>'+
      marks.map(t=>'<rect x="'+(300*t/last-(t?w:0))+'" y="6" width="'+w+'" height="12" fill="'+tone+'"/>').join("")+
      '<g class="hair">'+svgLine(0,0,0,24,"#142e2e",1)+'</g>';
    svg.onclick=e=>{
      const target=clickedFrame(e);
      const nearest=marks.reduce((best,k)=>Math.abs(k-target)<Math.abs(best-target)?k:best,Infinity);
      jump(Math.abs(target-nearest)<=1?nearest:target);
    };
    el("events").append(button,svg);
  }
  el("ticks").replaceChildren();
  for(let i=0;i<=last;i+=fps*Math.ceil(last/(6*fps)))el("ticks").appendChild(document.createElement("span")).textContent=i/fps+"s";
}
function render(t){
  frame=clamp(t,0,last);
  el("scrub").value=frame;el("time").textContent=fixed(frame/fps)+" s";
  el("back").disabled=frame===0;el("step").disabled=frame===last;
  drawPair();
  const shift="translate("+(300*frame/last)+" 0)";
  for(const node of document.querySelectorAll(".hair"))node.setAttribute("transform",shift);
  for(const [k,id] of ["position","angle"].entries()){
    const value=curves[mode][k][frame],node=el("dot"+k);
    el(id).textContent=fixed(value);node.setAttribute("cy",94-value/node.dataset.cap*76);
  }
  errors[mode][frame].forEach(([d,a],i)=>{
    el("d"+i).textContent=fixed(d)+" mm";
    el("a"+i).textContent=fixed(a)+"°";
    el("r"+i).classList.toggle("active",i===focusId);
  });
}
function stop(){
  cancelAnimationFrame(playback);playback=0;el("play").textContent="▶ Play";
}
function jump(t){stop();render(t)}
function play(){
  if(playback){stop();return}
  if(frame===last)render(0);
  el("play").textContent="Ⅱ Pause";
  let value=frame,prev=performance.now();
  function advance(now){
    value+=Math.max(0,now-prev)*fps*Number(el("speed").value)/1000;prev=now;
    if(Math.floor(value)!==frame)render(Math.floor(value));
    if(frame===last)stop();else playback=requestAnimationFrame(advance);
  }
  playback=requestAnimationFrame(advance);
}
function update(){
  const centered=focusId>=0;
  for(const b of document.querySelectorAll("[data-mode]")){
    b.hidden=!modes.includes(b.dataset.mode);
    b.setAttribute("aria-pressed",b.dataset.mode===mode);
  }
  el("opticalKey").hidden=!item.optical;
  for(const b of document.querySelectorAll("[data-focus]"))b.setAttribute("aria-pressed",+b.dataset.focus===focusId);
  el("trails").disabled=centered;
  el("forecast").textContent=labels[mode];
  const message=mode==="optical"
    ? "Tagged RGB-D updates after scoring at "+item.updates.filter(Boolean).length+
      " of "+scheduled.filter(Boolean).length+" one-second boundaries."
    : mode==="reset"?"Exact simulator state is supplied once per second.":"The forecast receives no later observations.";
  el("explain").textContent=(centered?
    "Both "+names[focusId]+" shapes are centered to isolate rotation. ":
    "Dotted lines mark height above the floor. ")+message;
  el("scope").textContent=(centered?"Showing the "+names[focusId]+" shape.":"Showing the mean across three shapes.")+
    " Select a point on either chart to inspect that frame.";
  curves={};
  for(const k of modes)curves[k]=[0,1].map(j=>errors[k].map(row=>
    centered?row[focusId][j]:mean(row.map(pair=>pair[j]))));
  buildEvents();chart("posChart",0);chart("rotChart",1);render(frame);
}
function scene(i,initial=false){
  stop();el("scene").selectedIndex=i;item=cases[i];last=item.truth.length-1;
  modes=Object.keys(tones).filter(k=>k in item);
  if(!modes.includes(mode))mode="forecast";
  scheduled=item.events.map((_,j)=>j>0 && j<last && j%fps===0);
  el("scrub").max=last;
  el("duration").textContent=" / "+fixed(last/fps)+" s";
  el("count").textContent=(i+1)+" of "+cases.length;
  errors={};
  for(const k of modes)errors[k]=item[k].map((poses,t)=>poses.map((p,j)=>difference(p,item.truth[t][j])));
  if(initial)frame=Math.min(fps+2,last);
  update();
}
cases.forEach((x,i)=>el("scene").add(new Option(x.name,i)));
names.forEach((name,i)=>{
  const b=document.createElement("button");b.dataset.focus=i;b.innerHTML=glyph(i)+name;el("focus").append(b);
});
el("scores").innerHTML=names.map((n,i)=>'<tr id="r'+i+'"><td>'+glyph(i)+n+
  '</td><td id="d'+i+'"></td><td id="a'+i+'"></td></tr>').join("");
el("scene").onchange=e=>scene(e.target.selectedIndex);
el("prev").onclick=()=>scene((el("scene").selectedIndex+cases.length-1)%cases.length);
el("next").onclick=()=>scene((el("scene").selectedIndex+1)%cases.length);
for(const b of document.querySelectorAll("[data-mode]"))b.onclick=()=>{mode=b.dataset.mode;update()};
for(const b of document.querySelectorAll("[data-focus]"))b.onclick=()=>{focusId=+b.dataset.focus;update()};
el("trails").onchange=drawPair;
el("top").onclick=()=>orbit(0,PI/2);
el("home").onclick=()=>orbit(homeYaw,homePitch);
el("play").onclick=play;
el("back").onclick=()=>jump(frame-1);
el("step").onclick=()=>jump(frame+1);
el("scrub").oninput=e=>jump(+e.target.value);
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
scene(0,true);
</script>
</body>
</html>
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    build_viewer(args.src, args.out)
