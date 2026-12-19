"""Single-file inspection of Franka camera frames, actions, forecasts and scores."""
from argparse import ArgumentParser
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pose_lab.audit import read
from pose_lab.geometry import FLOOR, HEIGHT
from reach_lab.audit import STUDIES, success
from reach_lab.robot import protocol


def encode(pixels):
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format='JPEG', quality=88)
    return 'data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode('ascii')


def trial(path, row):
    log = read(path.with_suffix('.json'))
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as z:
        def project(xy):
            p = np.column_stack((np.reshape(xy, (-1, 2)), np.full(np.size(xy)//2, FLOOR+HEIGHT)))
            t = z['T']
            image = (p-t[:3, 3])@t[:3, :3]@z['K'].T
            return (image[:, :2]/image[:, 2:]).round(2).tolist()

        photos, markers, steps = [], [], []
        for i, frame in enumerate(z['rgb']):
            photos.append(encode(frame))
            markers.append(project(z['observed'][i, :, :2]))
            if i >= len(z['actions']):
                break
            decision, sensor = log['plans'][i], row['sensors'][i]
            trace = sensor.get('reach', {})
            predicted = np.asarray(decision['predicted'])[0, :, :2]
            steps.append(dict(command=project(z['actions'][i, :4]), prediction=project(predicted),
                              time=decision['planning_ms'], primitive=trace.get('measured_primitive', 'probe'),
                              route=trace.get('route'), q=trace.get('q'), risk=trace.get('risk'),
                              drift=sensor['neighbor_endpoint_mm'], impulse=sensor['target_pair_Ns'],
                              candidates=trace.get('candidates'), feasible=trace.get('feasible')))
        if len(photos) != row['strokes']+1 or len(steps) != row['strokes']:
            raise ValueError('Camera and executed stroke counts do not match')
        return dict(photos=photos, markers=markers, steps=steps, goal=project(z['goal'])[0],
                    radius=float(.010*z['K'][0, 0]/(z['T'][2, 3]-FLOOR-HEIGHT)),
                    success=success(row), errors=row['distance_mm'], drift=row['max_endpoint_mm'],
                    status=row['status'])


def payload(root):
    out = {}
    for key, cond in STUDIES.items():
        study = read(root/f'scores/{key}.json')
        modes = protocol(cond)[0]
        cases = {}
        for row in study['cases']:
            split, i = row['split'], row['source_case']
            cases[split[0].upper()+f'{i:02d}'] = {
                m: trial(root/key/split/f'{m}-{i:03d}', row[m]) for m in modes}
        out[key] = cases
    return out


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Franka · Contact decisions</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f6ef;color:#123839;font:16px/1.5 system-ui,sans-serif}
main{max-width:1130px;margin:auto;padding:32px 22px}h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.04em;margin:6px 0}
small,.tag{color:#427071;font-size:13px}b{font-weight:650}.tag{font-weight:700;letter-spacing:.16em}
p{margin:4px 0 18px}select,button{font:inherit;color:inherit;border:1px solid #bccbc3;border-radius:6px;background:white;padding:7px 12px}
select,button{cursor:pointer}button.on{background:#124946;color:white}nav,.tabs{display:flex;flex-wrap:wrap;gap:7px;margin:14px 0}
section{display:grid;grid-template-columns:2fr 1fr;background:white;border:1px solid #d6dfd6;border-radius:12px;overflow:hidden}
article{padding:15px 24px}figure{margin:0;position:relative;align-self:center}
img,svg{width:100%;display:block}svg{position:absolute;top:0;left:0}h3{margin:0 0 10px}hr{border:none;border-top:1px solid #d6dfd6}
.row{display:flex;justify-content:space-between;padding:4px 0}.row b,td{font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:15px}td,th{padding:9px;text-align:right;border-bottom:1px solid #d6dfd6}
th:first-child,td:first-child{text-align:left}tr.active{background:#e4f0e9}.ok{color:#007661}.fail{color:#a34b2e}
@media(max-width:750px){section{grid-template-columns:1fr}main{padding:14px}article{padding:12px}td,th{font-size:12px;padding:6px 3px}}
</style>
<main><div class="tag">PHYSICAL AI SIMULATION LAB &nbsp; / &nbsp; V35–36</div>
<h1>Can Franka reach the goal without disturbing its neighbors?</h1>
<p>Choose a layout to compare the controllers on matching resets. Each frame is a recorded Isaac Sim camera view.</p>
<nav><select id="suite" aria-label="Study"><option value="robot">Primary · four policies</option><option value="confirm">Independent repeat</option><option value="lateral">Rotated · ±52°</option></select>
<select id="scene" aria-label="Layout"></select><select id="policy" aria-label="Policy"></select></nav>
<section><figure><img alt="Recorded RGB camera view" id="photo"><svg id="overlay" viewBox="0 0 640 360"></svg></figure><article id="facts"></article></section>
<div class="tabs" id="frames"></div>
<p><small>White ring = 10 mm goal. Black arrow = latest commanded stroke. Purple crosses = predicted centers after that stroke. Hollow white dots = observed centers. All projections use the top-face height.</small></p>
<h3>Final outcome on this layout</h3>
<table><thead><tr><th>Policy</th><th>Target miss</th><th>Max drift</th><th>Pushes</th><th>Joint test</th></tr></thead><tbody id="scores"></tbody></table>
<p><small>Success requires a final target error ≤10 mm and both neighbors within 20 mm of reset after every push. L and H refer to low and high target friction. Risk estimates concern the next endpoint. Action values are learned returns. Search time excludes sensing and actuation.</small></p>
</main>
<script>
const data=__DATA__, names={v34:'V34',reach:'V35 · Reach',value:'V36 · Value',full:'V36 · Full'};
const get=id=>document.getElementById(id), suite=get('suite'), scene=get('scene'), policy=get('policy');
const fmt=x=>x==null?'—':x.toFixed(2), mm=x=>fmt(x)+' mm';
const row=(a,b)=>'<div class="row"><span>'+a+'</span><b>'+b+'</b></div>';
const opts=(items,labels={})=>items.map(k=>'<option value="'+k+'">'+(labels[k]||k)+'</option>').join('');
const circle=([x,y],r,color)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="none" stroke="'+color+'" stroke-width="1.7"/>';
const cross=([x,y])=>'<path d="M'+(x-5)+' '+y+'h10M'+x+' '+(y-5)+'v10" stroke="#612079" stroke-width="2.6"/>';
let step=3;
function draw(){
 const group=data[suite.value][scene.value], item=group[policy.value], t=Math.min(step,item.steps.length), x=item.steps[t-1];
 get('photo').src=item.photos[t];
 let layer=circle(item.goal,item.radius,'white')+item.markers[t].map(p=>circle(p,3.3,'white')).join('');
 let rows=row('Target error',mm(item.errors[t]))+row('Neighbor drift',mm(x?x.drift:0));
 if(x){
  const [a,b]=x.command,angle=Math.atan2(b[1]-a[1],b[0]-a[0])*180/Math.PI;
  layer+='<path d="M'+a+'L'+b+'" stroke="white" stroke-width="4"/><path d="M'+a+'L'+b+'" stroke="#103536" stroke-width="2"/><path transform="translate('+b+')rotate('+angle+')" d="M0 0L-10 -5V5Z" fill="#103536"/>'+x.prediction.map(cross).join('');
  rows+=row('Direction',x.primitive)+row('Planned route',x.route||'—')+row('Planner',fmt(x.time)+' ms')+row('Pair impulse',x.impulse.toFixed(3)+' N·s')+'<hr>'+row('Action value',fmt(x.q))+row('Breach risk',x.risk==null?'—':fmt(100*x.risk)+'%')+row('Predicted joint hits',x.candidates?x.feasible+' / '+x.candidates:'—');
 }
 get('facts').innerHTML='<h3>'+(t?'After push '+t:'Initial scan')+'</h3>'+rows;
 get('overlay').innerHTML=layer;
 get('frames').innerHTML=item.photos.map((_,i)=>'<button class="'+(i===t?'on':'')+'" onclick="step='+i+';draw()">'+(i?'After push '+i:'Reset')+'</button>').join('');
 get('scores').innerHTML=Object.entries(group).map(([k,r])=>'<tr class="'+(k===policy.value?'active':'')+'"><td>'+names[k]+'</td><td>'+mm(r.errors.at(-1))+'</td><td>'+mm(r.drift)+'</td><td>'+r.steps.length+'</td><td class="'+(r.success?'ok':'fail')+'">'+(r.success?'Pass':'Miss')+'</td></tr>').join('');
}
function change(){
 const cases=data[suite.value];scene.innerHTML=opts(Object.keys(cases));scene.value='L00';
 policy.innerHTML=opts(Object.keys(cases.L00),names);policy.value='full';step=3;draw();
}
suite.onchange=change;scene.onchange=policy.onchange=draw;change();
</script></html>"""


def write(root):
    data = json.dumps(payload(root), allow_nan=False, separators=(',', ':'))
    dest = root/'replay.html'
    dest.write_text(PAGE.replace('__DATA__', data), encoding='utf8', newline='\n')
    print(dest, dest.stat().st_size, 'bytes')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    write(cli.parse_args().root)
