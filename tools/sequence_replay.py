"""Pack all V38 sensor views, matched trials and short policy traces as an offline viewer."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from pose_lab.audit import read
from pose_lab.geometry import FLOOR, HEIGHT
from sequence_lab.robot import BLOCKS, protocol
from tools.reach_replay import encode


def trial(stem, row):
    plans = read(stem.with_suffix('.json'))['plans']
    with np.load(stem.with_suffix('.npz')) as z:
        K, T = z['K'], z['T']

        def project(points):
            p = np.reshape(points, (-1, 2))
            xyz = np.column_stack((p, np.full(len(p), FLOOR+HEIGHT)))
            uv = (xyz-T[:3, 3])@T[:3, :3]@K.T
            return (uv[:, :2]/uv[:, 2:]).round(3).tolist()

        frames = []
        for i, camera in enumerate(z['rgb']):
            obs = z['observed'][i]
            frame = dict(image=encode(camera), obs=project(obs[:, :2]), error=row['distance_mm'][i],
                         drift=max(row['endpoint_mm'][i]))
            if i:
                decision = plans[i-1]
                step = row['sensors'][i-1]
                queue = np.array(decision['commands'])
                forecast = np.array(decision['predicted'])
                frame.update(cmd=project(queue[:, :4]), prediction=project(forecast[0, :, :2]),
                             route=step.get('route', 'probe'), time=decision['planning_ms'],
                             target_error=step.get('target_error_mm'),
                             move=step.get('move'), horizon=len(queue))
            frames.append(frame)
        if len(frames) != row['strokes']+1:
            raise ValueError('Missing image')
        return dict(frames=frames, goal=project(z['goal'])[0],
                    radius=float(.010*K[0, 0]/(T[2, 3]-FLOOR-HEIGHT)), ok=row['success'],
                    final=row['final_mm'], peak=row['max_endpoint_mm'], status=row['status'])


def build(root):
    studies = {}
    for block in BLOCKS:
        study = read(root/f'scores/{block}.json')
        layouts = {}
        for row in study['cases']:
            split, i = row['split'], row['case']
            layouts[f'{split[0].upper()}{i:02d}'] = {
                m: trial(root/block/split/f'{m}-{i:03d}', row[m]) for m in protocol(block)[0]}
        studies[block] = layouts
    blob = json.dumps(studies, separators=(',', ':'), allow_nan=False)
    (root/'replay.html').write_text(PAGE.replace('__TRIALS__', blob), encoding='utf8', newline='\n')


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Franka / V38 contact sequences</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b1421;color:#f2f6fa;font:16px/1.52 system-ui,sans-serif}
main{max-width:1100px;padding:28px;margin:auto}header{font-size:13px;color:#62ead4;font-weight:700;letter-spacing:.14em}
h1{font-size:clamp(24px,4vw,39px);margin:6px 0 4px;letter-spacing:-.03em}
p{color:#b2c6db;margin:0 0 18px}select,button{font:inherit;cursor:pointer;background:#162634;color:#e5efff;border:1px solid #38556b;border-radius:6px;padding:7px 12px}
nav,#steps{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}button.active{color:#0b1421;background:#62ead4}
section{display:grid;grid-template-columns:1.95fr 1fr;align-items:center;background:#132133;border-radius:12px;overflow:hidden}
figure{position:relative;margin:0}img,svg{display:block;width:100%}svg{position:absolute;left:0;top:0}article{padding:22px}
b,td{font-variant-numeric:tabular-nums}h2{font-size:20px;margin:0 0 14px}.metric{display:flex;justify-content:space-between;margin:7px 0}
small{font-size:14px;color:#a3bad0}table{border-collapse:collapse;width:100%;font-size:15px}td,th{text-align:right;padding:9px;border-bottom:1px solid #294157}td:first-child,th:first-child{text-align:left}
tr.selected{background:#183147}.ok{color:#62ead4}.bad{color:#ff9787}tr[data-policy]{cursor:pointer}
@media(max-width:740px){main{padding:14px}section{grid-template-columns:1fr}td,th{font-size:13px;padding:6px 3px}article{padding:12px}}
</style>
<main><header>PHYSICAL AI SIMULATION LAB &nbsp; / &nbsp; V38</header>
<h1>Can Franka make room for the target?</h1>
<p>Place yellow within 10 mm of the goal. Keep both neighbors within 20 mm of reset after every push.</p>
<nav><select id="suite" aria-label="Study"><option value="robot">Primary · 3 pushes</option><option value="confirm">Repeat · 3 pushes</option><option value="extended">Extended · 5 pushes</option></select>
<select id="scene" aria-label="Layout"></select><select id="policy" aria-label="Controller"></select></nav>
<section><figure><img id="photo" alt="Overhead RGB camera after the selected push"><svg id="overlay" viewBox="0 0 640 360"></svg></figure><article id="facts"></article></section>
<div id="steps"></div>
<p><small>The large white ring marks the goal. Small rings show RGB-D center estimates. Purple crosses show the forecast. The black arrow shows the issued stroke. A dashed line shows the proposed next push before replanning.</small></p>
<h2>Final scores on this layout</h2>
<table><thead><tr><th>Controller</th><th>Miss</th><th>Max drift</th><th>Pushes</th><th>Joint</th></tr></thead><tbody id="scores"></tbody></table>
<p><small>L and H indicate low and high target friction. Scores use PhysX centers. Times exclude sensing and actuation. All images come from the original trials.</small></p>
</main>
<script>
const data=__TRIALS__, names={v36:'V36 Full',greedy:'One step',target:'Target only',sequence:'V38 Sequence'};
const get=id=>document.getElementById(id), suite=get('suite'), scene=get('scene'), policy=get('policy');
const mm=x=>x.toFixed(2)+' mm', row=(a,b)=>'<div class="metric"><span>'+a+'</span><b>'+b+'</b></div>';
const opts=(o,labels={})=>Object.keys(o).map(k=>'<option value="'+k+'">'+(labels[k]||k)+'</option>').join('');
const circle=([x,y],r)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="none" stroke="white" stroke-width="1.7"/>';
const cross=([x,y])=>'<path d="M'+(x-5)+' '+y+'h10M'+x+' '+(y-5)+'v10" stroke="#65278b" stroke-width="2.6"/>';
let step=2;
function draw(){
 const group=data[suite.value][scene.value], item=group[policy.value], t=Math.min(step,item.frames.length-1), x=item.frames[t];
 get('photo').src=x.image;
 let layer=circle(item.goal,item.radius)+x.obs.map(p=>circle(p,3.3)).join('');
 let info=row('Target error',mm(x.error))+row('Neighbor drift',mm(x.drift));
 let heading='Reset';
 if(t){
  heading={probe:'Probe the target',move:'Move the obstacle',direct:'Direct push',detour:'Plan a detour'}[x.route];
  const [a,b,c,d]=x.cmd,angle=Math.atan2(b[1]-a[1],b[0]-a[0])*180/Math.PI;
  layer+='<path d="M'+a+'L'+b+'" stroke="white" stroke-width="4"/><path d="M'+a+'L'+b+'" stroke="#112034" stroke-width="2"/><path transform="translate('+b+')rotate('+angle+')" d="M0 0L-10 -5V5Z" fill="#112034"/>'+x.prediction.map(cross).join('');
  if(c)layer+='<path d="M'+c+'L'+d+'" stroke="#112034" stroke-dasharray="5 4" stroke-width="2.2"/>';
  info+=row('Planning',x.time.toFixed(1)+' ms')+row('Horizon',x.horizon);
  if(x.target_error!=null)info+=row('Forecast error',mm(x.target_error));
  if(x.move)info+=row('Obstacle motion',mm(x.move.displacement_mm))+row('Obstacle turn',x.move.turn_deg.toFixed(1)+'°');
 }
 get('facts').innerHTML='<h2>'+heading+'</h2>'+info;
 get('overlay').innerHTML=layer;
 get('steps').innerHTML=item.frames.map((_,i)=>'<button class="'+(i===t?'active':'')+'" onclick="step='+i+';draw()">'+(i?'After push '+i:'Reset')+'</button>').join('');
 get('scores').innerHTML=Object.entries(group).map(([k,r])=>'<tr data-policy="'+k+'" class="'+(k===policy.value?'selected':'')+'"><td>'+names[k]+'</td><td>'+mm(r.final)+'</td><td>'+mm(r.peak)+'</td><td>'+(r.frames.length-1)+'</td><td class="'+(r.ok?'ok':'bad')+'">'+(r.ok?'Pass':'Miss')+'</td></tr>').join('');
}
function change(){
 const cases=data[suite.value];scene.innerHTML=opts(cases);scene.value=suite.value==='robot'?'L04':'L00';
 policy.innerHTML=opts(cases.L00,names);policy.value='sequence';step=2;draw();
}
get('scores').onclick=e=>{const tr=e.target.closest('tr');if(tr){policy.value=tr.dataset.policy;draw()}};
suite.onchange=change;scene.onchange=policy.onchange=draw;change();
</script></html>
"""


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    build(cli.parse_args().root)
