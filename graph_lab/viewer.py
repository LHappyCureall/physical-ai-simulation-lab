"""Package 30 Hz V14 comparison examples as a standalone, offline HTML player."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def _preview(rgb):
    """Only display copies are compressed. Inference runs on the source images."""
    image = Image.fromarray(rgb)
    image.thumbnail((512, 288), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format='JPEG', quality=83, subsampling=0)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def _camera(data, frames, bodies):
    rgb, depth = data['rgb'], data['depth']
    valid, palette = data['valid'], data['palette']
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if (depth.ndim != 3 or depth.shape[0] != frames or depth.shape+(3,) != rgb.shape
            or rgb.dtype != np.uint8 or valid.shape != (frames, bodies)
            or not np.isin(valid, [0, 1]).all() or palette.shape != (bodies, 3)
            or not np.all((palette >= 0) & (palette <= 1))):
        raise ValueError('Invalid V14 camera frames, validity flags or palette')
    # A fixed, table-centred colour scale across every frame of this recording.
    pixels = depth[:, ::6, ::6]
    pixels = pixels[np.isfinite(pixels) & (pixels > 0)]
    if not pixels.size:
        raise ValueError('No valid depth samples')
    table = float(np.median(pixels))
    near, far = max(0., table-.095), table+.020
    stops = np.array([[255, 217, 107], [239, 128, 89], [98, 211, 187], [22, 84, 95], [12, 35, 50]])
    ramp = np.stack([np.interp(np.linspace(0, 4, 256), np.arange(5), channel)
                     for channel in stops.T], axis=1).astype('uint8')

    def depth_preview(z):
        good = np.isfinite(z) & (z > 0)
        fraction = (np.where(good, z, far)-near)/(far-near)
        colors = ramp[np.clip(fraction*255, 0, 255).astype('uint8')]
        colors[~good] = 0
        return _preview(colors)

    return dict(rgb=[_preview(im) for im in rgb], depth=[depth_preview(im) for im in depth],
                scale=[near, far], valid=valid.astype(int).tolist(), palette=palette.tolist())


def _read(path):
    with np.load(path, allow_pickle=False) as data:
        truth = data['truth']
        if truth.ndim != 3 or truth.shape[-1] != 2 or min(truth.shape[:2]) < 2:
            raise ValueError('Expected at least two frames and two bodies')
        f, n, _ = truth.shape
        attrs, limit, events = data['attrs'], data['limit'], data['events']
        if (attrs.shape != (n, 3) or not np.isfinite(attrs).all() or (attrs[:, :2] <= 0).any()
                or limit.shape != (2,) or not np.isfinite(limit).all() or (limit <= 0).any()
                or events.shape != (f,) or not np.isin(events, [0, 1]).all()):
            raise ValueError('Invalid mass, radius, arena or event data')
        item = dict(id=Path(path).stem, events=events.astype(int).tolist(),
                    attrs=attrs.astype(float).round(7).tolist(), limit=(limit.astype(float)*1000).tolist())
        keys = ['truth', 'independent', 'joint', 'gnn']
        if 'feedback' in data:
            item.update(_camera(data, f, n))
            keys.append('feedback')
        for key in keys:
            xy = data[key]
            if xy.shape != truth.shape or not np.isfinite(xy).all():
                raise ValueError(f'Invalid {key} track, expected finite XY positions')
            item[key] = (xy.astype(float)*1000).round(5).tolist()
        return item


def build_viewer(src, out):
    """Input is one .npz per case. Coordinates are converted from m to mm."""
    cases = [_read(path) for path in sorted(Path(src).glob('*.npz'))]
    if not cases:
        raise ValueError('No replay archives in this directory')
    cases.sort(key=lambda item: 'rgb' not in item)
    payload = json.dumps(cases, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    out = Path(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(PAGE.replace('__GRAPH_ARCHIVE__', payload), encoding='utf8', newline='\n')
    print(f'Built {len(cases)} replays in {out.stat().st_size/1e6:.2f} MB')


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>When contacts overlap · Physical AI Simulation Lab</title>
<style>
*{box-sizing:border-box}
[hidden]{display:none!important}
:root{--ink:#123936;--muted:#50655f;--paper:#f8f6ee;--line:#cad2c7;--sea:#006957;
  --rust:#a63c15;--mono:Consolas,"SFMono-Regular",monospace}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.4 "Segoe UI",Arial,sans-serif;
  font-variant-numeric:tabular-nums}
main{width:min(1280px,94%);margin:auto;padding-bottom:28px}
h1,h2,p,figure{margin:0}
p,small,footer{color:var(--muted)}
a{color:var(--sea);text-underline-offset:3px}
header,.hero,nav,.group,.tools,.controls,figcaption,.key,.legend,.row,footer,.ramp{
  display:flex;align-items:center;gap:10px}
header,.hero,nav,figcaption,.row,footer,.controls{justify-content:space-between}
header{height:52px;border-bottom:1px solid var(--line)}
header strong{font-size:17px;letter-spacing:-.045em}
header strong:before{content:"";width:17px;height:17px;display:inline-block;vertical-align:-2px;margin-right:9px;
  background:repeating-linear-gradient(120deg,var(--ink) 0 4px,transparent 4px 6px);border-radius:3px}
header a{font-weight:600;font-size:14px}
.hero{padding:16px 0 18px;gap:20px}
.hero p{max-width:405px;font-size:14px}
h1{font:normal clamp(34px,4.1vw,60px)/1.1 Georgia,serif;letter-spacing:-.045em}
em,.serial{color:var(--rust)}
h2{font-weight:650;font-size:18px;letter-spacing:-.03em}
.serial,.kicker,output,.lane,td{font:600 13px/1.4 var(--mono)}
.serial,.kicker{text-transform:uppercase;letter-spacing:.08em;font-size:12px}
.kicker{color:var(--muted);font-size:11px}
nav{padding:11px 0;border-top:1px solid var(--line);flex-wrap:wrap}
button,select,input{cursor:pointer;accent-color:var(--sea);color:inherit}
input{margin:0}
button,select{background:transparent;border:1px solid #acbcb4;border-radius:18px;
  min-height:34px;padding:4px 12px;font:600 14px "Segoe UI",Arial,sans-serif}
select{font:600 14px var(--mono);color:var(--rust)}
button:hover:not(:disabled),select:hover{background:#e6ece1}
button:disabled{opacity:.42;cursor:default}
:focus-visible{outline:3px solid #da6125;outline-offset:2px}
.round{padding:0;border-radius:50%;width:34px;font:19px/1 Arial,sans-serif}
.group{gap:6px;flex-wrap:wrap}
#mode button{display:inline-flex;align-items:center;gap:7px;font-size:13px}
button[aria-pressed=true],#play{color:white;background:var(--ink);border-color:var(--ink)}
button[aria-pressed=true]:hover:not(:disabled),#play:hover{background:var(--sea)}
.key:before,#mode button[aria-pressed=true]:before{content:"";display:inline-block;
  width:8px;height:8px;border-radius:50%;background:var(--tone,#b9efd3)}
#scene{max-width:min(49vw,245px)}
.deck{display:grid;grid-template-columns:minmax(0,3fr) minmax(312px,1fr);gap:22px}
section,figure,aside{min-width:0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}
figcaption{height:35px;gap:4px;margin-bottom:6px}
figcaption small{font:600 12px var(--mono)}
#view{gap:4px}
#view button{font-size:12px;min-height:27px;padding:2px 9px}
canvas,img{display:block;width:100%;height:auto;background:#0c3534;border-radius:12px}
#camera{aspect-ratio:16/9;object-fit:contain}
.legend{flex-wrap:wrap;gap:6px 19px;font-size:13px;margin:9px 0 5px}
.legend span,.legend label{display:inline-flex;gap:6px;align-items:center}
.legend label{cursor:pointer}
.legend svg{height:13px;width:23px;overflow:visible}
.ramp{margin-top:5px;font:12px var(--mono);gap:7px}
.ramp b{width:100px;height:8px;border-radius:5px;
  background:linear-gradient(90deg,#ffd96b,#ef8059,#62d3bb,#16545f,#0c2332)}
#explain,.note{font-size:13px}
.timeline{border-top:1px solid var(--line);padding-top:12px;margin-top:15px}
.controls{flex-wrap:wrap;margin-bottom:8px}
.tools{gap:5px}
#play{min-width:80px}
#speed{color:var(--ink);font-size:13px;padding:3px 7px}
output{color:var(--rust);font-size:16px}
#clock small{font:13px var(--mono)}
.ruler{display:grid;grid-template-columns:145px 1fr;align-items:center;column-gap:16px;padding-right:13px}
#scrub{width:calc(100% + 16px);margin:0 -8px;height:25px}
.lane{display:flex;justify-content:space-between;gap:4px;align-items:center;min-height:24px;
  font-size:12px;border:0;padding:2px 5px 2px 0;border-radius:4px}
.lane b{color:var(--muted);font-size:11px}
.lane span{display:flex;align-items:center;gap:5px}
.lane span:before{content:"";width:8px;height:8px;border-radius:2px;background:var(--tone)}
.track{width:100%;height:22px;display:block;cursor:crosshair;overflow:visible}
#ticks{display:flex;justify-content:space-between;color:var(--muted);font:11px var(--mono);padding-top:3px}
#ticks span{width:0;display:flex;justify-content:center;white-space:nowrap}
.note{padding-top:9px}
aside{border-left:1px solid var(--line);padding-left:21px}
#now{font:normal 51px/1.13 Georgia,serif;letter-spacing:-.05em}
#reading{font:normal 24px Georgia,serif;color:var(--rust);margin-bottom:9px}
#chart{display:block;width:100%;height:auto;cursor:crosshair;overflow:visible}
.key{gap:6px}
.active{font-weight:700;color:var(--sea)}
table{border-collapse:collapse;width:100%;text-align:right;margin-top:8px}
th{font-size:12px;color:var(--muted);font-weight:600}
td,th{padding:6px 0;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
#metrics td:first-child{font:14px "Segoe UI",Arial,sans-serif}
#metrics .active td:first-child{font-weight:700}
.id{display:inline-block;width:20px;line-height:20px;border-radius:50%;text-align:center;
  border:1px solid #0001;color:#13292c;font-size:12px}
#objects{padding-top:16px}
footer{border-top:1px solid var(--line);margin-top:18px;padding-top:12px;font-size:13px;
  align-items:flex-start;gap:26px}
footer p{flex:1}
footer strong{color:var(--ink)}
@media(max-width:1110px){
  .hero p{max-width:330px}
  .deck{grid-template-columns:minmax(0,1fr)}
  aside{border-left:0;padding:14px 0 0;border-top:1px solid var(--line);
    display:grid;grid-template-columns:1fr 1fr;gap:26px}
  #objects{padding-top:0}
  #chart{max-height:146px}
}
@media(max-width:820px){
  .hero{display:block;padding:12px 0}
  .hero p{max-width:none;padding-top:7px}
  .serial{font-size:11px}
  .pair{gap:8px}
  figcaption small{display:none}
  figcaption{margin-bottom:3px}
  nav{gap:8px;padding:10px 0 5px}
  #mode button{font-size:12px;padding:4px 10px}
  #mode .kicker{display:none}
  aside{gap:14px}
  footer{flex-direction:column;gap:6px}
}
@media(max-width:640px){
  header strong{font-size:15px}
  header a{font-size:12px}
  #mode{width:100%;gap:4px;flex-wrap:nowrap}
  #mode button{font-size:12px;flex:1;padding:5px 4px;justify-content:center;white-space:nowrap}
  #mode button[aria-pressed=true]:before{display:none}
  .arm .pair{grid-template-columns:minmax(0,1fr)}
  .arm figcaption small{display:inline}
  #view button{padding:1px 7px;min-height:25px}
  .hero p,.legend,#explain,.note{font-size:12px}
  .legend{gap:6px 13px}
  aside{grid-template-columns:1fr}
  #now{font-size:42px}
  .ruler{grid-template-columns:102px 1fr;column-gap:10px}
  .lane{font-size:11px}
  .lane span{gap:3px}
  .lane span:before{width:5px;height:6px}
  h2{font-size:16px}
  #ticks span:nth-child(even){display:none}
  #clock small,#sceneCount{display:none}
  #play{min-width:65px;padding:4px 8px}
  canvas,img{border-radius:8px}
  #chart{max-height:none}
}
@media(max-width:379px){
  #clock output{font-size:13px}
  .controls{gap:3px}
  .tools{gap:3px}
}
</style>
</head>
<body>
<main>
<header>
  <strong>Physical AI Simulation Lab</strong>
  <a href="https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/GRAPH.md"
     target="_blank" rel="noopener">Methods ↗</a>
</header>
<div class="hero">
  <div>
    <div class="serial">V14 / Contact graphs</div>
    <h1>When contacts <em>overlap</em></h1>
  </div>
  <p>Follow a sphere as it meets two neighbors. Switch models at the same instant to see how a small change propagates through the scene.</p>
</div>
<nav aria-label="Replay settings">
  <div class="group">
    <label for="scene" class="kicker">Example</label>
    <button class="round" id="prev" aria-label="Previous example">‹</button>
    <select id="scene"></select>
    <button class="round" id="next" aria-label="Next example">›</button>
    <small id="sceneCount"></small>
  </div>
  <div class="group" id="mode" role="group" aria-label="Forecast model">
    <span class="kicker">Forecast</span>
    <button data-mode="independent" aria-pressed="false">V13</button>
    <button data-mode="joint" aria-pressed="false">Joint</button>
    <button data-mode="gnn" aria-pressed="true">GNN</button>
    <button data-mode="feedback" aria-pressed="false">GNN + RGB-D</button>
  </div>
</nav>
<div class="deck">
<section aria-label="Synchronized replay">
  <div class="pair">
    <figure>
      <figcaption><h2>Isaac Sim</h2><small id="recorded">Recorded graph</small>
        <div id="view" role="group" aria-label="Recording view" class="group">
          <button data-view="rgb" aria-pressed="true">RGB</button>
          <button data-view="depth" aria-pressed="false">Depth</button>
          <button data-view="truth" aria-pressed="false">Graph</button>
        </div>
      </figcaption>
      <img id="camera" alt="Recorded overhead camera" hidden>
      <canvas id="truth" aria-label="Recorded positions"></canvas>
    </figure>
    <figure>
      <figcaption><h2 id="forecast"></h2><small id="loop"></small></figcaption>
      <canvas id="prediction" aria-label="Forecast positions"></canvas>
    </figure>
  </div>
  <div id="depthKey" class="ramp" hidden>
    <span id="near"></span><b></b><span id="far"></span>
  </div>
  <div class="legend">
    <span><svg viewBox="0 0 24 13" aria-hidden="true"><path d="M1 7H22L16 2M22 7L16 12" fill="none" stroke="#123936" stroke-width="2"/></svg>Frame motion</span>
    <span><svg viewBox="0 0 24 13" aria-hidden="true"><path d="M1 11Q16 12 22 2" fill="none" stroke="#007b6c" stroke-width="3" stroke-linecap="round"/></svg>0.3 s trail</span>
    <span><svg viewBox="0 0 24 13" aria-hidden="true"><path d="M2 11Q12 -5 22 11" fill="none" stroke="#b4491b" stroke-width="3"/></svg>Gap ≤ 5 mm</span>
    <label><input type="checkbox" id="ghost" checked>True positions</label>
  </div>
  <p id="explain"></p>
  <div class="timeline">
    <div class="controls">
      <div class="tools">
        <button id="play">▶ Play</button>
        <button class="round" id="back" aria-label="Previous frame">‹</button>
        <button class="round" id="step" aria-label="Next frame">›</button>
        <select id="speed" aria-label="Playback speed">
          <option value="0.25">¼×</option><option value="0.5" selected>½×</option>
          <option value="1">1×</option><option value="2">2×</option>
        </select>
      </div>
      <div id="clock"><output id="time" for="scrub"></output><small id="duration"></small></div>
    </div>
    <div class="ruler">
      <span class="kicker">Jump to next</span>
      <input type="range" id="scrub" min="0" max="300" value="0" step="1" aria-label="Replay frame">
    </div>
    <div class="ruler" id="events"></div>
    <div class="ruler"><div></div><div id="ticks"></div></div>
    <p class="note">Choose a track label to seek to the next interval. Shared marks use contact sensors for Franka and a proximity and impulse test for the other scenes.</p>
  </div>
</section>
<aside aria-label="Error measurements">
  <div>
    <h2>Mean position error</h2>
    <div id="reading"><span id="now"></span> mm</div>
    <svg id="chart" viewBox="0 0 300 136" role="img" aria-label="Position error over time by model" preserveAspectRatio="none"></svg>
    <table aria-label="Position error in millimeters">
      <thead><tr><th>Forecast</th><th>Now</th><th>Replay mean</th></tr></thead>
      <tbody id="metrics"></tbody>
    </table>
    <p class="note">Errors in mm average the distance to each sphere’s recorded center. The replay mean includes all future frames at 30 Hz.</p>
  </div>
  <div id="objects">
    <h2>Per sphere</h2>
    <table aria-label="Physical attributes, estimated state availability and position error">
      <thead><tr><th>ID</th><th>Mass</th><th>Radius</th><th id="estimate">RGB-D</th><th>Error</th></tr></thead>
      <tbody id="bodyRows"></tbody>
    </table>
    <p class="note" id="observations"></p>
  </div>
</aside>
</div>
<footer>
  <p><strong>Read the graph.</strong> Arrows indicate motion since the previous displayed frame. Dotted lines connect predictions to recorded positions. Curved links mark pairs within 5 mm at the displayed instant.</p>
  <p><strong>Read the timeline.</strong> Selected examples play at 30 Hz. Brief contacts can occur between frames, so event marks can appear without a visible link. The study reports scores at the simulation rate.</p>
</footer>
</main>
<script type="application/json" id="data">__GRAPH_ARCHIVE__</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
const cases=JSON.parse(el("data").textContent);
const modes={
  independent:["V13","#a63c15","V13 sums the responses of individual contact pairs at each step."],
  joint:["Joint","#906f09","The joint solver couples the impulses on bodies that share a contact."],
  gnn:["GNN","#006957","The graph neural network exchanges information between neighboring contacts."],
  feedback:["GNN + RGB-D","#455991","After scoring, this forecast uses overhead RGB-D estimates every third frame (10 Hz)."]
};
const defaults=["#ffad77","#81dec8","#f4d574","#a8b5ff","#f29db0","#d2e785"];
const fps=30, fixed=x=>x.toFixed(2);
const distance=([x,y],[u,v])=>Math.hypot(x-u,y-v);
const mean=values=>values.reduce((a,b)=>a+b)/values.length;
let item, frame=0, mode="gnn", view="rgb", curves, scores, last, keys, colors, playback=0;
const svgLine=(x,y,u,v,c,w=1)=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'"/>';

function draw(name,track){
  const canvas=el(name), ctx=canvas.getContext("2d");
  const W=canvas.width, H=canvas.height, scale=W/(2*item.limit[0]);
  const center=([x,y])=>[W/2+x*scale,H/2-y*scale];
  const bg=ctx.createRadialGradient(W*.35,H*.35,45,W/2,H/2,W*.71);
  bg.addColorStop(0,"#184a48");bg.addColorStop(1,"#092d2e");
  ctx.fillStyle=bg;ctx.fillRect(0,0,W,H);ctx.lineCap="round";
  function line(a,b,width,color){
    ctx.strokeStyle=color;ctx.lineWidth=width;
    ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();
  }
  function disc(x,y,r){ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2)}
  const unit=(item.limit[0]<360?50:100)*scale;
  for(let k=-Math.ceil(W/2/unit);k<=Math.ceil(W/2/unit);k++){
    const c=k?"#ffffff11":"#ffffff32";
    line([W/2+k*unit,0],[W/2+k*unit,H],1.6,c);
    line([0,H/2+k*unit],[W,H/2+k*unit],1.6,c);
  }
  ctx.strokeStyle="#95b9a080";ctx.lineWidth=5;ctx.strokeRect(1,1,W-2,H-2);
  const pos=item[track][frame].map(center);
  const radius=item.attrs.map(a=>a[1]*1000*scale);
  pos.forEach(([x,y],i)=>{
    for(let t=Math.max(1,frame-8);t<=frame;t++){
      const fade=(10-frame+t)/10;
      ctx.globalAlpha=fade*.78;
      line(center(item[track][t-1][i]),center(item[track][t][i]),4+fade*6,colors[i]);
    }
    ctx.globalAlpha=1;
    if(track!=="truth" && el("ghost").checked){
      const [tx,ty]=center(item.truth[frame][i]);
      ctx.setLineDash([5,8]);
      line([x,y],[tx,ty],3.5,colors[i]+"e6");
      disc(tx,ty,radius[i]);ctx.strokeStyle=colors[i]+"af";ctx.lineWidth=3;ctx.stroke();
      ctx.setLineDash([]);
      disc(tx,ty,5);ctx.fillStyle=colors[i];ctx.fill();
    }
  });
  // These links visualize displayed geometry, independently of physics-rate event labels.
  for(let i=0;i<pos.length;i++) for(let j=0;j<i;j++){
    const d=distance(pos[i],pos[j]);
    if(d>radius[i]+radius[j]+5*scale || d<1e-8)continue;
    const [x,y]=pos[i],[u,v]=pos[j];
    const mx=(x+u)/2,my=(y+v)/2;
    const r=(radius[i]+radius[j])*1.57;
    const turn=((v-y)*(mx-W/2)-(u-x)*(my-H/2))>0?-1:1;
    const ax=mx+turn*r*(v-y)/d,ay=my-turn*r*(u-x)/d;
    ctx.strokeStyle="#ff996f";ctx.lineWidth=10;
    ctx.beginPath();ctx.moveTo(x,y);ctx.quadraticCurveTo(ax,ay,u,v);ctx.stroke();
    disc((mx+ax)/2,(my+ay)/2,8);ctx.fillStyle="#ffdb9e";ctx.fill();
  }
  pos.forEach(([x,y],i)=>{
    const r=radius[i];
    const fill=ctx.createRadialGradient(x-r*.34,y-r*.47,0,x,y,r);
    fill.addColorStop(0,"#fffced");fill.addColorStop(.61,colors[i]);fill.addColorStop(1,colors[i]+"d5");
    disc(x+4,y+7,r);ctx.fillStyle="#03171766";ctx.fill();
    disc(x,y,r);ctx.fillStyle=fill;ctx.fill();
    ctx.strokeStyle=colors[i];ctx.lineWidth=3;ctx.stroke();
    ctx.textBaseline="middle";ctx.textAlign="center";
    ctx.fillStyle="#0e2a30";ctx.font="bold "+Math.round(.9*r)+"px Segoe UI,sans-serif";
    ctx.fillText(i+1,x,y+2);
  });
  if(!frame)return;
  pos.forEach(([x,y],i)=>{
    const prior=center(item[track][frame-1][i]);
    const d=distance(prior,[x,y]);
    if(d<scale*.35)return;
    const dx=(x-prior[0])/d,dy=(y-prior[1])/d;
    const start=radius[i]+10, len=39+Math.min(62,d*1.3);
    const inside=Math.min(dx>0?(W-15-x)/dx:dx<0?(15-x)/dx:Infinity,
                          dy>0?(H-15-y)/dy:dy<0?(15-y)/dy:Infinity);
    const at=inside<start+len?-start:start+len;
    const tip=[x+at*dx,y+at*dy],tail=[tip[0]-len*dx,tip[1]-len*dy];
    for(const [width,color] of [[11,"#093233aa"],[5,"#fffef4"]]){
      line(tail,tip,width,color);
      for(const side of [-1,1])
        line(tip,[tip[0]-17*dx+side*11*dy,tip[1]-17*dy-side*11*dx],width,color);
    }
  });
}

function buildScores(){
  scores={};curves={};
  for(const key of keys){
    scores[key]=item[key].map((xy,t)=>xy.map((p,i)=>distance(p,item.truth[t][i])));
    curves[key]=scores[key].map(mean);
  }
  el("metrics").innerHTML=keys.map(k=>
    '<tr id="row-'+k+'"><td><span class="key" style="--tone:'+modes[k][1]+'">'+modes[k][0]+
    '</span></td><td id="v-'+k+'"></td><td>'+fixed(mean(curves[k].slice(1)))+'</td></tr>').join("");
  el("estimate").hidden=!item.valid;
  el("bodyRows").innerHTML=item.attrs.map(([mass,radius],i)=>
    '<tr><td><span class="id" style="background:'+colors[i]+'">'+(i+1)+'</span></td>'+
    '<td>'+Math.round(mass*1000)+' g</td><td>'+Math.round(radius*1000)+' mm</td>'+
    (item.valid?'<td id="valid-'+i+'"></td>':'')+'<td id="error-'+i+'"></td></tr>').join("");
  el("observations").textContent=item.valid?
    "RGB-D shows whether the camera supplied a valid state estimate for each sphere. The track marks frames with estimates for all spheres.":
    "Numbers identify the same sphere across both views. The left graph uses recorded positions.";
}
function clickedFrame(e){
  const rect=e.currentTarget.getBoundingClientRect();
  return Math.round((e.clientX-rect.left)*last/rect.width);
}
function buildChart(){
  const peak=Math.max(...Object.values(curves).flat());
  const step=peak>250?100:peak>60?25:peak>10?5:1;
  const ceiling=Math.max(step,Math.ceil(peak/step)*step);
  const Y=v=>110-v/ceiling*89;
  let svg='<g font-family="Consolas,monospace" font-size="11" fill="#50655f">'+
    '<text x="0" y="11">'+ceiling+' mm</text>';
  for(let i=0;i<=4;i++) svg+=svgLine(0,21+i*22.25,300,21+i*22.25,"#ccd3ca",.8);
  for(let i=0;i<=4;i++){
    const anchor=i===0?"start":i===4?"end":"middle";
    svg+='<text x="'+i*75+'" y="128" text-anchor="'+anchor+'">'+Number(fixed(last*i/(fps*4)))+'s</text>';
  }
  for(const k of [...keys.filter(k=>k!==mode),mode]){
    const points=curves[k].map((v,t)=>(300*t/last).toFixed(3)+","+Y(v).toFixed(3)).join(" ");
    svg+='<polyline fill="none" stroke="'+modes[k][1]+'" stroke-linejoin="round" '+
      'stroke-width="'+(mode===k?2.3:1.3)+'" opacity="'+(mode===k?1:.6)+'" points="'+points+'"/>';
  }
  svg+='<g id="cursor">'+svgLine(0,16,0,114,"#123936")+
    '<circle cx="0" cy="0" id="dot" r="4" fill="'+modes[mode][1]+'" stroke="white" stroke-width="1.5"/></g></g>';
  el("chart").innerHTML=svg;
  el("chart").onclick=e=>jump(clickedFrame(e));
  el("dot").dataset.ceiling=ceiling;
}
function buildEvents(){
  const lanes=[["Shared","#b4491b",item.events]];
  if(item.valid)lanes.push(["RGB-D","#455991",item.valid.map(row=>row.every(Boolean))]);
  el("events").replaceChildren();
  for(const [label,tone,flags] of lanes){
    const marks=flags.flatMap((yes,k)=>yes?[k]:[]);
    const button=document.createElement("button");
    button.className="lane";button.style.setProperty("--tone",tone);
    button.innerHTML="<span>"+label+"</span><b>"+marks.length+" ›</b>";
    button.disabled=!marks.length;
    button.title="Jump to next marked frame";
    button.onclick=()=>jump(marks.find(t=>t>frame)??marks[0]);
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.classList.add("track");
    svg.setAttribute("viewBox","0 0 300 24");
    svg.setAttribute("preserveAspectRatio","none");
    const w=Math.max(1,300/last);
    svg.innerHTML='<rect y="4" width="300" height="16" fill="#e4e9df" rx="2"/>'+
      marks.map(t=>'<rect x="'+(300*t/last-(t?w:0))+'" y="6" width="'+w+'" height="12" fill="'+tone+'"/>').join("")+
      '<g class="hair">'+svgLine(0,0,0,24,"#142e2e",1)+'</g>';
    svg.onclick=e=>{
      const target=clickedFrame(e);
      const nearest=marks.reduce((best,k)=>Math.abs(k-target)<Math.abs(best-target)?k:best,Infinity);
      jump(Math.abs(target-nearest)<6?nearest:target);
    };
    el("events").append(button,svg);
  }
  el("ticks").replaceChildren();
  for(let i=0;i<=4;i++)el("ticks").appendChild(document.createElement("span")).textContent=
    Number(fixed(last*i/(fps*4)))+"s";
}
function render(t){
  frame=Math.min(last,Math.max(0,t));
  el("scrub").value=frame;
  el("time").textContent=fixed(frame/fps)+" s";
  el("back").disabled=frame===0;
  el("step").disabled=frame===last;
  if(view==="truth")draw("truth","truth");
  else el("camera").src=item[view][frame];
  draw("prediction",mode);
  el("now").textContent=fixed(curves[mode][frame]);
  const shift="translate("+(300*frame/last)+" 0)";
  for(const node of document.querySelectorAll(".hair,#cursor"))node.setAttribute("transform",shift);
  el("dot").setAttribute("cy",110-curves[mode][frame]/el("dot").dataset.ceiling*89);
  for(const key of keys){
    el("v-"+key).textContent=fixed(curves[key][frame]);
    el("row-"+key).classList.toggle("active",key===mode);
  }
  scores[mode][frame].forEach((v,i)=>{
    el("error-"+i).textContent=fixed(v)+" mm";
    if(item.valid)el("valid-"+i).textContent=item.valid[frame][i]?"Yes":"—";
  });
}
function stop(){
  cancelAnimationFrame(playback);
  playback=0;
  el("play").textContent="▶ Play";
}
function jump(t){stop();render(t)}
function play(){
  if(playback){stop();return}
  if(frame===last)render(0);
  el("play").textContent="Ⅱ Pause";
  let value=frame,prev=performance.now();
  function advance(now){
    value+=Math.max(0,now-prev)*fps*Number(el("speed").value)/1000;
    prev=now;
    if(Math.floor(value)!==frame)render(Math.floor(value));
    if(frame===last)stop();
    else playback=requestAnimationFrame(advance);
  }
  playback=requestAnimationFrame(advance);
}
function setMode(key){
  mode=key;
  for(const b of document.querySelectorAll("[data-mode]")){
    b.hidden=!keys.includes(b.dataset.mode);
    b.setAttribute("aria-pressed",b.dataset.mode===key);
  }
  el("forecast").textContent=modes[key][0];
  el("loop").textContent=key==="feedback"?"Vision feedback":"Open loop";
  el("explain").textContent=modes[key][2];
  buildChart();
  render(frame);
}
function setView(key){
  view=key;
  for(const b of document.querySelectorAll("[data-view]"))b.setAttribute("aria-pressed",b.dataset.view===key);
  el("camera").hidden=key==="truth";
  el("truth").hidden=key!=="truth";
  el("depthKey").hidden=key!=="depth";
  if(key==="depth"){
    el("near").textContent="Near "+item.scale[0].toFixed(3)+" m";
    el("far").textContent=item.scale[1].toFixed(3)+" m far";
  }
  if(key!=="truth")el("camera").alt=key==="rgb"?"Overhead RGB frame":"Color-coded optical depth";
}
function setScene(index){
  stop();el("scene").selectedIndex=index;
  item=cases[index];keys=Object.keys(modes).filter(k=>k in item);
  colors=item.palette?item.palette.map(c=>"#"+c.map(v=>Math.round(68+187*Math.sqrt(v)).toString(16).padStart(2,"0")).join("")):
    item.attrs.map((_,i)=>defaults[i%defaults.length]);
  last=item.truth.length-1;
  el("scrub").max=last;
  el("duration").textContent=" / "+fixed(last/fps)+" s";
  el("sceneCount").textContent=(index+1)+" of "+cases.length+" · "+item.attrs.length+" spheres";
  document.querySelector(".deck").classList.toggle("arm",!!item.rgb);
  el("view").hidden=!item.rgb;
  el("recorded").hidden=!!item.rgb;
  for(const canvas of document.querySelectorAll("canvas")){
    canvas.width=960;canvas.height=Math.round(960*item.limit[1]/item.limit[0]);
  }
  buildScores();buildEvents();
  setView(item.rgb?"rgb":"truth");
  frame=Math.max(0,item.events.findIndex(Boolean));
  setMode(keys.includes(mode)?mode:"gnn");
}
cases.forEach((x,i)=>el("scene").add(new Option(x.id,i)));
el("scene").onchange=e=>setScene(e.target.selectedIndex);
el("prev").onclick=()=>setScene((el("scene").selectedIndex+cases.length-1)%cases.length);
el("next").onclick=()=>setScene((el("scene").selectedIndex+1)%cases.length);
for(const b of document.querySelectorAll("[data-mode]"))b.onclick=()=>setMode(b.dataset.mode);
for(const b of document.querySelectorAll("[data-view]"))b.onclick=()=>{setView(b.dataset.view);render(frame)};
el("ghost").onchange=()=>render(frame);
el("play").onclick=play;
el("back").onclick=()=>jump(frame-1);
el("step").onclick=()=>jump(frame+1);
el("scrub").oninput=e=>jump(+e.target.value);
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
setScene(0);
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
