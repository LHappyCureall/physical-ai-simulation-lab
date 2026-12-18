"""Build the self-contained V13 comparison player from a 30 Hz replay archive."""
import argparse
import json
from pathlib import Path

import numpy as np


TRACKS = ("truth", "analytic", "nominal", "learned", "ensemble", "projected", "feedback")


def _read(archive):
    with np.load(archive, allow_pickle=False) as source:
        labels = source["ids"]
        if labels.ndim != 1 or labels.dtype.kind not in "US" or not labels.size:
            raise ValueError("Expected a nonempty vector of replay IDs")
        labels = labels.astype(str).tolist()
        if len(set(labels)) != len(labels):
            raise ValueError("Duplicate replay IDs")
        k = len(labels)
        shapes = dict(n=(k,), attrs=(k, 6, 3), actions=(k, 300, 6, 2), events=(k, 300, 4))
        shapes.update({name: (k, 301, 6, 2) for name in TRACKS})
        data = {name: source[name] for name in shapes}
        for name, shape in shapes.items():
            field = data[name]
            if field.shape != shape or field.dtype.kind not in "fibu" or not np.isfinite(field).all():
                raise ValueError(f"Expected finite {name} with shape {shape}")
        if not np.isin(data["n"], [4, 6]).all() or not np.isin(data["events"], [0, 1]).all():
            raise ValueError("Invalid object count or event flag")

    cases = []
    for index, label in enumerate(labels):
        n = int(data["n"][index])
        attrs = data["attrs"][index, :n]
        if np.any(attrs[:, :2] <= 0):
            raise ValueError(f"Nonpositive mass or radius in {label}")
        record = dict(id=label, attrs=attrs.astype(float).round(7).tolist(),
                      events=data["events"][index].astype(int).tolist())
        # Remove padding and serialize XY coordinates in mm, applied forces in N.
        for name in (*TRACKS, "actions"):
            values = data[name][index, :, :n].astype(float)
            record[name] = (values.round(6) if name == "actions"
                            else (values * 1000).round(4)).tolist()
        cases.append(record)
    return cases


def build_viewer(archive: Path, output: Path):
    cases = _read(archive)
    payload = json.dumps(cases, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(PAGE.replace("__IMPACT_DATA__", payload), encoding="utf-8", newline="\n")
    print(f"Built {len(cases)} replays, {output.stat().st_size / 1e6:.2f} MB")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>When collisions cascade · Physical AI Simulation Lab</title>
<style>
*{box-sizing:border-box}
:root{--ink:#123936;--muted:#50655f;--paper:#f8f6ee;--line:#cad2c7;--sea:#006957;
  --rust:#a63c15;--blue:#455991;--mono:Consolas,"SFMono-Regular",monospace}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.42 "Segoe UI",Arial,sans-serif;
  font-variant-numeric:tabular-nums}
main{width:min(1270px,94%);margin:auto;padding-bottom:25px}
h1,h2,p,figure{margin:0}
p,small,footer{color:var(--muted)}
a{color:var(--sea);text-underline-offset:3px}
header,.hero,nav,.group,.tools,.controls,.caption,.key,.legend,.row,footer{
  display:flex;align-items:center;gap:10px}
header,.hero,nav,.caption,.row,footer{justify-content:space-between}
header{height:53px;border-bottom:1px solid var(--line)}
header strong{font-size:17px;letter-spacing:-.045em}
header strong:before{content:"";width:17px;height:17px;display:inline-block;vertical-align:-2px;margin-right:9px;
  background:repeating-linear-gradient(120deg,var(--ink) 0 4px,transparent 4px 6px);border-radius:3px}
header a{font-weight:600;font-size:14px}
.hero{padding:15px 0 19px;gap:20px}
.hero p{max-width:420px;font-size:14px}
h1{font:normal clamp(34px,4.2vw,60px)/1.12 Georgia,serif;letter-spacing:-.045em}
em,.serial{color:var(--rust)}
h2{font-weight:650;font-size:18px;letter-spacing:-.03em}
.serial,.kicker,output,select,.lane,.readout,td{font:600 13px/1.4 var(--mono)}
.serial,.kicker{text-transform:uppercase;letter-spacing:.08em;font-size:12px}
.kicker{color:var(--muted);font-size:11px}
nav{padding:12px 0 15px;border-top:1px solid var(--line);flex-wrap:wrap}
button,select,input{cursor:pointer;accent-color:var(--sea);color:inherit}
button,select{background:transparent;border:1px solid #acbcb4;border-radius:18px;
  min-height:34px;padding:4px 12px;font:600 14px "Segoe UI",Arial,sans-serif}
select{font:600 14px var(--mono);color:var(--rust)}
button:hover:not(:disabled),select:hover{background:#e6ece1}
button:disabled{opacity:.38;cursor:default}
:focus-visible{outline:3px solid #da6125;outline-offset:2px}
.round{padding:0;border-radius:50%;width:34px;font:19px/1 Arial,sans-serif}
.group{gap:6px;flex-wrap:wrap}
#mode{gap:4px}
#mode button{display:flex;align-items:center;gap:7px;font-size:13px}
#mode button[aria-pressed=true],#play{color:white;background:var(--ink);border-color:var(--ink)}
#mode button[aria-pressed=true]:before,.key:before{content:"";display:inline-block;
  width:8px;height:8px;border-radius:50%;background:currentColor}
#mode button[aria-pressed=true]:before{background:#b9efd3}
.deck{display:grid;grid-template-columns:minmax(0,3fr) minmax(294px,1fr);
  grid-template-areas:"stages stats" "timeline stats";gap:14px 25px}
#stages{grid-area:stages;min-width:0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:13px}
.caption{height:31px;gap:4px;margin-bottom:6px}
.caption small{font-size:13px}
canvas{width:100%;aspect-ratio:1;display:block;border-radius:13px;background:#0c3534}
.legend{flex-wrap:wrap;gap:5px 20px;font-size:13px;padding-top:9px}
.legend span{display:inline-flex;gap:7px;align-items:center}
.legend svg{height:13px;width:24px;overflow:visible}
.legend label{display:inline-flex;align-items:center;gap:4px;cursor:pointer}
#ghost{margin:0 2px 0 0}
#explain{font-size:13px;margin-top:3px}
#timeline{grid-area:timeline;min-width:0;border-top:1px solid var(--line);padding-top:11px}
.controls{justify-content:space-between;flex-wrap:wrap;margin-bottom:5px}
.tools{gap:5px}
#play{min-width:80px}
#play:hover{background:var(--sea)}
#speed{color:var(--ink);font-size:13px;padding:3px 7px}
output{color:var(--rust);font-size:16px}
#clock small{font:13px var(--mono)}
.ruler{display:grid;grid-template-columns:148px 1fr;align-items:center;column-gap:12px;padding-right:10px}
#scrub{width:calc(100% + 16px);margin:0 -8px;height:26px}
.lane{display:flex;justify-content:space-between;gap:4px;align-items:center;min-height:25px;
  font-size:12px;border:0;padding:2px 5px 2px 0;border-radius:4px}
.lane b{color:var(--muted);font-size:11px}
.lane span{display:flex;align-items:center;gap:6px}
.lane span:before{content:"";width:8px;height:8px;border-radius:2px;background:var(--tone)}
.track{width:100%;height:24px;display:block;cursor:crosshair;overflow:visible}
#ticks{display:flex;justify-content:space-between;color:var(--muted);font:11px var(--mono)}
#ticks span{width:0;display:flex;justify-content:center;white-space:nowrap}
#stats{grid-area:stats;min-width:0;border-left:1px solid var(--line);padding-left:23px}
#now{font:normal 54px/1.13 Georgia,serif;letter-spacing:-.05em}
#reading{font:normal 24px Georgia,serif;color:var(--rust);margin:6px 0 10px}
.chart{margin:21px 0 14px}
#chart{display:block;width:100%;height:auto;cursor:crosshair;overflow:visible}
.summary{padding-top:10px}
.summary .row{font-size:14px;line-height:1.85}
.key{gap:8px}
.key:before{background:var(--tone)}
.summary .row.active{font-weight:700}
.summary p,.note{font-size:13px}
table{border-collapse:collapse;width:100%;text-align:right;margin-top:9px}
th{font-size:12px;color:var(--muted);font-weight:600}
th:first-child,td:first-child{text-align:left}
td,th{padding:7px 0;border-bottom:1px solid var(--line)}
.id{display:inline-block;width:20px;line-height:20px;border-radius:50%;text-align:center;
  border:1px solid #0001;color:#13292c;font-size:12px}
#objects h2{padding-top:15px;border-top:1px solid var(--line)}
.note{padding-top:11px}
footer{border-top:1px solid var(--line);margin-top:18px;padding-top:13px;font-size:13px;
  align-items:flex-start;gap:22px}
footer p{max-width:760px}
footer strong{color:var(--ink)}
@media(max-width:1060px){
  .hero p{max-width:340px}
  #mode{width:100%;gap:6px}
  .deck{grid-template-columns:minmax(0,1fr);grid-template-areas:"stages" "timeline" "stats"}
  #stats{border-left:0;padding:13px 0 0;border-top:1px solid var(--line);
    display:grid;grid-template-columns:1fr 1fr;gap:26px}
  #objects h2{border:0;padding:0}
  #chart{max-height:150px}
  .chart{margin:10px 0}
}
@media(max-width:760px){
  .hero{display:block;padding:12px 0}
  .hero p{max-width:none;padding-top:7px}
  .serial{font-size:11px}
  .pair{gap:8px}
  .caption small{display:none}
  .caption{margin-bottom:3px}
  nav{gap:8px;padding:10px 0 6px}
  #mode button{font-size:12px;padding:4px 10px}
  #mode .kicker{display:none}
  #stats{gap:14px}
  footer{flex-direction:column;gap:6px}
}
@media(max-width:600px){
  header strong{font-size:15px}
  header a{font-size:12px}
  #mode{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:5px}
  #mode button{padding:5px 2px;justify-content:center;white-space:nowrap}
  #mode button[aria-pressed=true]:before{display:none}
  .hero p,.legend,#explain{font-size:12px}
  .legend{gap:6px 12px}
  #stats{grid-template-columns:1fr}
  #now{font-size:42px}
  .ruler{grid-template-columns:110px 1fr;column-gap:9px}
  .lane{font-size:11px}
  .lane span{gap:3px}
  .lane span:before{width:5px;height:6px}
  h2{font-size:16px}
  #ticks span:nth-child(even){display:none}
  #ticks span:last-child{display:flex}
  #clock small,#sceneCount{display:none}
  #play{min-width:64px;padding:4px 8px}
  canvas{border-radius:7px}
  #chart{max-height:none}
}
@media(max-width:379px){
  #clock output{font-size:13px}
  .controls{gap:4px}
  .tools{gap:3px}
}
</style>
</head>
<body>
<main>
<header>
  <strong>Physical AI Simulation Lab</strong>
  <a href="https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/IMPACT.md"
     target="_blank" rel="noopener">Methods ↗</a>
</header>
<div class="hero">
  <div>
    <div class="serial">V13 / Multi-object dynamics</div>
    <h1>When collisions <em>cascade</em></h1>
  </div>
  <p>Follow a 10-second sequence of impacts and force reversals. Switch forecasts at the same instant to see how errors spread between spheres.</p>
</div>
<nav aria-label="Replay settings">
  <div class="group">
    <label for="scene" class="kicker">Example</label>
    <button class="round" id="prev" aria-label="Previous example">‹</button>
    <select id="scene"></select>
    <button class="round" id="next" aria-label="Next example">›</button>
    <small id="sceneCount"></small>
  </div>
  <div class="group" id="mode" role="group" aria-label="Forecast mode">
    <span class="kicker">Forecast</span>
    <button data-mode="analytic" aria-pressed="false">Newton</button>
    <button data-mode="nominal" aria-pressed="false">Calibrated</button>
    <button data-mode="learned" aria-pressed="true">Learned</button>
    <button data-mode="ensemble" aria-pressed="false">Ensemble</button>
    <button data-mode="projected" aria-pressed="false">Repaired</button>
    <button data-mode="feedback" aria-pressed="false">1 Hz feedback</button>
  </div>
</nav>
<div class="deck">
  <section id="stages" aria-label="Synchronized arena views">
    <div class="pair">
      <figure>
        <figcaption class="caption"><h2>Isaac Sim</h2><small>Recorded state</small></figcaption>
        <canvas width="900" height="900" id="truth" aria-label="Recorded sphere positions"></canvas>
      </figure>
      <figure>
        <figcaption class="caption"><h2 id="forecast">Learned</h2><small id="loop">Open loop</small></figcaption>
        <canvas width="900" height="900" id="prediction" aria-label="Predicted sphere positions"></canvas>
      </figure>
    </div>
    <div class="legend">
      <span><svg viewBox="0 0 24 13" aria-hidden="true"><path d="M1 7H22L16 2M22 7L16 12" fill="none" stroke="#123936" stroke-width="2"/></svg>Applied force</span>
      <span><svg viewBox="0 0 24 13" aria-hidden="true"><path d="M1 11Q16 12 22 2" fill="none" stroke="#007b6c" stroke-width="3" stroke-linecap="round"/></svg>0.4 s trail</span>
      <label><input type="checkbox" id="ghost" checked>Show true positions</label>
      <span>0.9 m square</span>
    </div>
    <p id="explain"></p>
  </section>
  <section id="stats" aria-label="Error measurements">
    <div>
      <h2>Mean position error</h2>
      <div id="reading"><span id="now"></span> mm</div>
      <p class="note" style="padding-top:0">Distance from each sphere to its recorded position, averaged over this frame.</p>
      <div class="chart">
        <svg id="chart" viewBox="0 0 300 136" role="img" aria-label="Mean error by time for all forecasts" preserveAspectRatio="none"></svg>
        <div class="summary">
          <div class="row kicker"><span>Forecast</span><span>This frame</span></div>
          <div id="metrics"></div>
        </div>
      </div>
    </div>
    <div id="objects">
      <h2>Per sphere</h2>
      <table aria-label="Sphere mass, radius, force magnitude and current position error">
        <thead><tr><th>ID</th><th>Mass</th><th>Radius</th><th>Force</th><th>Error</th></tr></thead>
        <tbody id="bodyRows"></tbody>
      </table>
      <p class="note">Sphere IDs and colors match across both views. A dotted line connects each prediction to its recorded center.</p>
    </div>
  </section>
  <section id="timeline" aria-label="Playback and event tracks">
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
      <div id="clock"><output id="time" for="scrub"></output><small> / 10.00 s</small></div>
    </div>
    <div class="ruler">
      <span class="kicker">Next event ↓</span>
      <input type="range" id="scrub" min="0" max="300" value="0" step="1" aria-label="Replay frame">
    </div>
    <div class="ruler" id="events"></div>
    <div class="ruler"><div></div><div id="ticks"></div></div>
    <p class="note">Select a label to jump to the next marked interval. Each tick denotes one 1/30 s window with at least one event. The player stops at its end.</p>
  </section>
</div>
<footer>
  <p><strong>Reading the tracks.</strong> A chain links two different pairs that collide within 400 ms and share a sphere. The last row marks a chain where a force on one of those spheres reversed within 250 ms of the second impact.</p>
  <p>Selected examples only. Positions and arrows are sampled at 30 Hz. Brief force changes can occur between frames.</p>
</footer>
</main>
<script type="application/json" id="data">__IMPACT_DATA__</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
const cases=JSON.parse(el("data").textContent);
const modes={
  analytic:["Newton","#a63c15","The Newton baseline uses the known restitution settings and corrects overlap after impact."],
  nominal:["Calibrated","#906f09","This formula uses the known restitution settings and a calibrated displacement rule."],
  learned:["Learned","#006957","The learned contact model predicts from the initial state and prescribed forces without later observations."],
  ensemble:["Ensemble","#18758c","This estimate combines nine learned trajectories. The combined positions may overlap even when individual forecasts are valid."],
  projected:["Repaired","#913b82","The ensemble estimate separates overlapping pairs and clamps positions to the walls in each frame. This correction does not affect later motion."],
  feedback:["1 Hz feedback","#455991","The model receives a noisy state update once per second. At each boundary the player shows the prediction before that update."]
};
const lanes=[["Impact","#26766c"],["Chain","#a63c15"],["Reversal","#5267a0"],["Both","#773966"]];
const colors=["#ffad77","#81dec8","#f4d574","#a8b5ff","#f29db0","#d2e785"];
const fps=30, last=300;
let item, frame=0, mode="learned", curves, scores, marks, playback=0;
const norm=([x,y])=>Math.hypot(x,y);
const distance=([x,y],[u,v])=>Math.hypot(x-u,y-v);
const fixed=x=>x.toFixed(2);
const svgLine=(x,y,u,v,c,w=1)=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'"/>';
const center=([x,y])=>[450+x,450-y];

function draw(name, track){
  const ctx=el(name).getContext("2d");
  const bg=ctx.createRadialGradient(390,300,45,455,480,650);
  bg.addColorStop(0,"#184a48");
  bg.addColorStop(1,"#092d2e");
  ctx.fillStyle=bg;
  ctx.fillRect(0,0,900,900);
  ctx.lineCap="round";
  function line(a,b,width,color){
    ctx.strokeStyle=color;ctx.lineWidth=width;
    ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();
  }
  function disc(x,y,r){
    ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);
  }
  for(let j=50;j<900;j+=100){
    const c=j===450?"#ffffff2f":"#ffffff11";
    line([j,0],[j,900],1.7,c);
    line([0,j],[900,j],1.7,c);
  }
  ctx.strokeStyle="#95b9a080";
  ctx.lineWidth=5;
  ctx.strokeRect(1,1,898,898);

  // Trails stop at the latest state refresh. Each whole second is scored first.
  const first=track==="feedback" && frame>0
    ? Math.max(frame-12,fps*Math.floor((frame-1)/fps)+1) : Math.max(0,frame-12);
  const positions=item[track][frame].map(center);
  positions.forEach(([x,y],i)=>{
    for(let j=first+1;j<=frame;j++){
      const fade=(13-frame+j)/13;
      ctx.globalAlpha=fade*.88;
      line(center(item[track][j-1][i]),center(item[track][j][i]),4+fade*5,colors[i]);
    }
    ctx.globalAlpha=1;
    if(track!=="truth" && el("ghost").checked){
      const [tx,ty]=center(item.truth[frame][i]);
      ctx.setLineDash([5,8]);
      line([x,y],[tx,ty],3.5,colors[i]+"e6");
      disc(tx,ty,item.attrs[i][1]*1000);
      ctx.strokeStyle=colors[i]+"af";ctx.lineWidth=3;ctx.stroke();
      ctx.setLineDash([]);
      disc(tx,ty,5);ctx.fillStyle=colors[i];ctx.fill();
    }
  });
  positions.forEach(([x,y],i)=>{
    const r=item.attrs[i][1]*1000;
    const fill=ctx.createRadialGradient(x-r*.34,y-r*.47,0,x,y,r);
    fill.addColorStop(0,"#fffced");
    fill.addColorStop(.61,colors[i]);
    fill.addColorStop(1,colors[i]+"cd");
    disc(x+4,y+8,r);
    ctx.fillStyle="#03171766";ctx.fill();
    disc(x,y,r);ctx.fillStyle=fill;ctx.fill();
    ctx.strokeStyle=colors[i];ctx.lineWidth=3;ctx.stroke();
    ctx.textBaseline="middle";ctx.textAlign="center";
    ctx.fillStyle="#0e2a30";ctx.font="bold 41px Segoe UI, sans-serif";
    ctx.fillText(i+1,x,y+2);
  });
  // At a wall draw the same vector into the sphere, leaving its ID visible.
  if(frame<last) positions.forEach(([x,y],i)=>{
    const [fx,fy]=item.actions[frame][i], magnitude=Math.hypot(fx,fy);
    if(!magnitude) return;
    const dx=fx/magnitude, dy=-fy/magnitude;
    const start=item.attrs[i][1]*1000+9;
    const length=54+Math.min(90,magnitude*75);
    const offset=start+length;
    const inside=Math.min(dx>0?(885-x)/dx:dx<0?(15-x)/dx:Infinity,
                          dy>0?(885-y)/dy:dy<0?(15-y)/dy:Infinity);
    const tip=inside<offset?-start:offset;
    const p=[x+tip*dx,y+tip*dy], tail=[p[0]-length*dx,p[1]-length*dy];
    for(const [width,color] of [[14,"#093233a0"],[7,"#fffeee"]]){
      line(tail,p,width,color);
      for(const side of [-1,1]) line(p,[p[0]-22*dx+side*16*dy,p[1]-22*dy-side*16*dx],width,color);
    }
  });
}

function buildScores(){
  scores={};curves={};
  for(const name of Object.keys(modes)){
    scores[name]=item[name].map((xy,t)=>xy.map((p,i)=>distance(p,item.truth[t][i])));
    curves[name]=scores[name].map(row=>row.reduce((a,b)=>a+b)/row.length);
  }
  el("metrics").innerHTML=Object.entries(modes).map(([key,[label,tone]])=>
    '<div id="row-'+key+'" class="row"><span class="key" style="--tone:'+tone+'">'+label+
    '</span><span class="readout" id="v-'+key+'"></span></div>').join("");
  el("bodyRows").innerHTML=item.attrs.map(([mass,radius],i)=>
    '<tr><td><span class="id" style="background:'+colors[i]+'">'+(i+1)+'</span></td>'+
    '<td>'+Math.round(mass*1000)+' g</td><td>'+Math.round(radius*1000)+' mm</td>'+
    '<td id="force-'+i+'"></td><td id="error-'+i+'"></td></tr>').join("");
}

function buildChart(){
  const peak=Math.max(...Object.values(curves).flat());
  const step=peak>250?100:peak>60?25:peak>10?5:1;
  const ceiling=Math.max(step,Math.ceil(peak/step)*step);
  const Y=v=>110-v/ceiling*89;
  let svg='<g font-family="Consolas,monospace" font-size="11" fill="#50655f">'+
    '<text x="0" y="11">'+ceiling+' mm</text>';
  for(let i=0;i<=4;i++) svg+=svgLine(0,21+i*22.25,300,21+i*22.25,"#ccd3ca",.8);
  for(let i=0;i<=10;i+=2){
    const anchor=i===0?"start":i===10?"end":"middle";
    svg+='<text x="'+i*30+'" y="128" text-anchor="'+anchor+'">'+i+'s</text>';
  }
  for(const key of [...Object.keys(modes).filter(k=>k!==mode),mode]){
    const points=curves[key].map((v,j)=>j+","+Y(v).toFixed(3)).join(" ");
    svg+='<polyline fill="none" stroke="'+modes[key][1]+'" stroke-linejoin="round" '+
      'stroke-width="'+(mode===key?2.3:1.3)+'" opacity="'+(mode===key?1:.62)+'" points="'+points+'"/>';
  }
  svg+='<g id="cursor">'+svgLine(0,16,0,114,"#123936")+
    '<circle cx="0" cy="0" id="dot" r="4" fill="'+modes[mode][1]+'" stroke="white" stroke-width="1.5"/></g></g>';
  el("chart").innerHTML=svg;
  el("chart").onclick=e=>jump(clickedFrame(e));
  el("dot").dataset.ceiling=ceiling;
}
function clickedFrame(e){
  const b=e.currentTarget.getBoundingClientRect();
  return Math.round((e.clientX-b.left)*last/b.width);
}

function buildEvents(){
  marks=lanes.map((_,i)=>item.events.flatMap((e,k)=>e[i]?[k+1]:[]));
  el("events").replaceChildren();
  lanes.forEach(([name,tone],i)=>{
    const button=document.createElement("button");
    button.className="lane";button.style.setProperty("--tone",tone);
    button.innerHTML="<span>"+name+"</span><b>"+marks[i].length+" ›</b>";
    button.disabled=!marks[i].length;
    button.title="Jump to next marked interval";
    button.onclick=()=>jump(marks[i].find(t=>t>frame) ?? marks[i][0]);
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.classList.add("track");
    svg.setAttribute("viewBox","0 0 300 24");
    svg.setAttribute("preserveAspectRatio","none");
    svg.innerHTML='<rect y="4" width="300" height="16" fill="#e4e9df" rx="2"/>'+
      marks[i].map(t=>'<rect x="'+(t-1)+'" y="6" width="1" height="12" fill="'+tone+'"/>').join("")+
      '<g class="hair">'+svgLine(0,0,0,24,"#142e2e",1)+'</g>';
    svg.onclick=e=>{
      const target=clickedFrame(e);
      const nearest=marks[i].reduce((best,k)=>Math.abs(k-target)<Math.abs(best-target)?k:best,Infinity);
      jump(Math.abs(target-nearest)<6?nearest:target);
    };
    el("events").append(button,svg);
  });
}
function render(t){
  frame=Math.min(last,Math.max(0,t));
  el("scrub").value=frame;
  el("time").textContent=fixed(frame/fps)+" s";
  el("back").disabled=frame===0;
  el("step").disabled=frame===last;
  draw("truth","truth");
  draw("prediction",mode);
  el("now").textContent=fixed(curves[mode][frame]);
  const shift="translate("+frame+" 0)";
  for(const node of document.querySelectorAll(".hair,#cursor")) node.setAttribute("transform",shift);
  el("dot").setAttribute("cy",110-curves[mode][frame]/el("dot").dataset.ceiling*89);
  for(const key of Object.keys(modes)){
    el("v-"+key).textContent=fixed(curves[key][frame])+" mm";
    el("row-"+key).classList.toggle("active",key===mode);
  }
  scores[mode][frame].forEach((v,i)=>{
    el("error-"+i).textContent=fixed(v)+" mm";
    el("force-"+i).textContent=frame<last?fixed(norm(item.actions[frame][i]))+" N":"—";
  });
}
function stop(){
  cancelAnimationFrame(playback);
  playback=0;
  el("play").textContent="▶ Play";
}
function jump(t){
  stop();render(t);
}
function play(){
  if(playback){stop();return}
  if(frame===last) render(0);
  el("play").textContent="Ⅱ Pause";
  let value=frame, prev=performance.now();
  function advance(now){
    value+=Math.max(0,now-prev)*fps*Number(el("speed").value)/1000;
    prev=now;
    if(Math.floor(value)!==frame) render(Math.floor(value));
    if(frame===last) stop();
    else playback=requestAnimationFrame(advance);
  }
  playback=requestAnimationFrame(advance);
}

function setMode(key){
  mode=key;
  for(const b of document.querySelectorAll("[data-mode]")) b.setAttribute("aria-pressed",b.dataset.mode===key);
  el("forecast").textContent=modes[key][0];
  el("loop").textContent=key==="feedback"?"State refresh":"Open loop";
  el("explain").textContent=modes[key][2];
  buildChart();
  render(frame);
}
function setScene(index,initial=false){
  stop();el("scene").selectedIndex=index;
  item=cases[index];
  el("sceneCount").textContent=(index+1)+" of "+cases.length+" · "+item.attrs.length+" spheres";
  buildScores();buildEvents();
  if(initial) frame=marks[3].find(t=>t>=60&&t<150) ?? 60;
  setMode(mode);
}
cases.forEach((x,i)=>el("scene").add(new Option(x.id,i)));
for(let i=0;i<=10;i++) el("ticks").appendChild(document.createElement("span")).textContent=i+"s";
el("scene").onchange=e=>setScene(e.target.selectedIndex);
el("prev").onclick=()=>setScene((el("scene").selectedIndex+cases.length-1)%cases.length);
el("next").onclick=()=>setScene((el("scene").selectedIndex+1)%cases.length);
for(const b of document.querySelectorAll("[data-mode]")) b.onclick=()=>setMode(b.dataset.mode);
el("ghost").onchange=()=>render(frame);
el("play").onclick=play;
el("back").onclick=()=>jump(frame-1);
el("step").onclick=()=>jump(frame+1);
el("scrub").oninput=e=>jump(+e.target.value);
document.addEventListener("visibilitychange",()=>{if(document.hidden) stop()});
setScene(0,true);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_viewer(args.archive, args.output)
