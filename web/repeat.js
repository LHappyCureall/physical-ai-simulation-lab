'use strict'
;(()=>{
const data=window.REPEAT148
const $=id=>document.getElementById(id)
const arg=new URLSearchParams(location.search)
const num=v=>Number(v).toFixed(2)
const pretty=s=>s[0].toUpperCase()+s.slice(1)
const label=r=>pretty(r.split)+' '+String(r.case).padStart(3,'0')
const id=r=>r.split+'-'+r.case
const tbl=(name,headers,values)=>{
 $(''+name).innerHTML='<thead><tr>'+headers.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+
    values.map(row=>'<tr>'+row.map((v,i)=>i?'<td>'+v+'</td>':'<th scope="row">'+v+'</th>').join('')+'</tr>').join('')+'</tbody>'
}
const {paired,gate,ablate}=data.summary
const a=paired.v144,b=paired.full
const spin=data.rotation[3],diff=paired.changes.v144
const pct=n=>num(n*100/108)+'%'
$('findings').innerHTML=[
 ['Joint success',pct(b.successes),b.successes+'/108 · V144 '+pct(a.successes)],
 ['Planning P95',num(b.p95_ms)+' ms',b.calls+' calls · V144 '+num(a.p95_ms)+' ms'],
 ['Four-step rotation',num(spin.after)+'°',spin.n+' sequences · V142 '+num(spin.before)+'°']
].map(([title,value,detail])=>'<div><span>'+title+'</span><strong>'+value+'</strong><small>'+detail+'</small></div>').join('')
$('gain').textContent='Both policies passed '+diff.both+' layouts. V148 gained '+diff.gained+' passes and lost '+diff.lost+'. Neither policy passed the other '+diff.neither+'. The 95% paired bootstrap interval for the change in success rate spans '+paired.gain_ci_pp.map(num).join(' to ')+' percentage points.'
tbl('pairs',['Scene','V144','V148','Breaches¹'],[...Object.entries(paired.families),['overall',paired]].map(([name,r])=>[pretty(name),r.v144.successes+'/'+r.full.layouts,r.full.successes+'/'+r.full.layouts,r.v144.breaches+' → '+r.full.breaches]))
tbl('spin',['Pushes','Sequences','V142','V148'],data.rotation.map((r,i)=>[i+1,r.n,num(r.before)+'°',num(r.after)+'°']))
$('spinNote').textContent='¹ Neighbor limit exceeded, V144 → V148. A sequence is eligible only when all commands were executed. The four-step mean has a 95% interval of '+spin.after_ci95.map(num).join('° to ')+'°. '+spin.below_10_deg+' of '+spin.n+' final errors were below 10°.'
tbl('controls',['Variant','Passes','Breaches','P95 (ms)'],Object.entries({full:'Full V148',twin:'Full repeat',nolateral:'No side correction',noearly:'V141 brake only',norl:'V143 returns',nobudget:'V144 search',nospin:'V142 rotation'}).map(([k,title])=>[title,ablate[k].successes+'/12',ablate[k].breaches,num(ablate[k].p95_ms)]))
const twin=ablate.repeat
$('twin').textContent='The same closed-loop policy was run twice per layout, each time with a fresh RGB-D stream. The two runs matched on '+twin.camera+' complete image streams, '+twin.commands+' command histories, '+twin.physical+' physical trajectories and '+twin.success+' pass or fail outcomes. The 12 layouts are a diagnostic sample.'
$('gate').textContent='Qualification on 12 other layouts gave '+gate.v144.successes+' passes for V144 and '+gate.full.successes+' for V148. '+(data.release.default==='full'?'V148 passed all release checks.':'V46 remains the default. The release requires at least 82 passes, a gain over V144, no extra breaches, planning P95 under 80 ms and stable four-step accuracy, among other checks.')
const options=(a,fn)=>a.map((v,i)=>'<option value="'+i+'">'+fn(v,i)+'</option>').join('')
const films=[...document.querySelectorAll('[data-film]')]
function film(k){
 const r=data.films[k],movie=$('movie')
 for(const el of films)el.setAttribute('aria-pressed',el.dataset.film===k)
 movie.pause()
 movie.poster='v148-'+k+'.png'
 movie.src='v148-'+k+'.mp4'
 $('caption').textContent=k==='studio'?'Four independent scenes · Franka, first V148 trial in each family.':label(r)+' · Push '+r.push+' · V148 finished '+num(r.full.final_mm)+' mm from goal with '+num(r.full.peak_mm)+' mm peak drift.'
 $('jump').hidden=k==='studio'
 $('jump').onclick=()=>{const index=data.cases.findIndex(c=>id(c)===id(r));if(index>=0)open(index,r.push,r.tick)}
}
films.forEach(btn=>btn.onclick=()=>film(btn.dataset.film))
film(films.some(btn=>btn.dataset.film===arg.get('film'))?arg.get('film'):'early')

const tapes=data.tapes
const worst=tapes.reduce((k,r,i)=>Math.max(...r.streams[0])>Math.max(...tapes[k].streams[0])?i:k,0)
const colors=['#ff956c','#e4c05a','#8cabff','#c9a8fa','#64efc0']
const names=['Write state · across repeats','Separate first · across repeats','Rebuild · across repeats','Rebuild · vs continuous','Replay probe · vs continuous']
$('tape').innerHTML=options(tapes,label)
const seg=(x,y,u,v,color,dash='')=>'<line x1="'+x+'" x2="'+u+'" y1="'+y+'" y2="'+v+'" stroke="'+color+'" stroke-dasharray="'+dash+'" vector-effect="non-scaling-stroke"/>'
const text=(x,y,s)=>'<text x="'+x+'" y="'+y+'" fill="#d5deec" font-family="monospace" font-size="13">'+s+'</text>'
function chart(){
 const row=tapes[+$('tape').value],lines=row.streams
 const n=lines[0].length-1,t=+$('cursor').value
 const top=Math.max(4,Math.ceil(Math.max(...lines.flat())/4)*4)
 const w=Math.max(280,$('plot').parentElement.clientWidth-46),h=238
 const x=i=>45+(w-59)*i/n, y=v=>h-22-(h-43)*v/top
 let html=text(5,12,'mm')
 for(let j=0;j<=4;j++)html+=seg(x(0),y(top*j/4),x(n),y(top*j/4),'#3a4962')+text(6,y(top*j/4)+4,top*j/4)
 for(let k=0;k<5;k++)html+='<path fill="none" stroke-width="2" stroke="'+colors[k]+'" d="M'+lines[k].map((v,j)=>x(j).toFixed(2)+' '+y(v).toFixed(2)).join('L')+'"/>'
 html+=seg(x(t),15,x(t),h-14,'white','3 3')
 $('plot').setAttribute('viewBox','0 0 '+w+' '+h)
 $('plot').innerHTML=html+lines.map((line,i)=>'<circle r="4" fill="'+colors[i]+'" cx="'+x(t)+'" cy="'+y(line[t])+'"/>').join('')
 $('legend').innerHTML=lines.map((line,i)=>'<div><i style="background:'+colors[i]+'"></i>'+names[i]+'<b>'+num(line[t])+' mm</b></div>').join('')
 $('tick').textContent=t+' / '+n
}
function tape(i){
 $('tape').value=i
 const line=tapes[i].streams[0]
 $('cursor').max=line.length-1
 $('cursor').value=line.indexOf(Math.max(...line))
 chart()
}
$('tape').onchange=()=>tape(+$('tape').value)
$('worst').onclick=()=>tape(worst)
$('cursor').oninput=chart
window.addEventListener('resize',chart)
tape(worst)

const cases=data.cases
const pair=c=>c.full.passed?(c.v144.passed?'both':'gained'):(c.v144.passed?'lost':'neither')
const types={all:'All',both:'Both passed',gained:'Gained',lost:'Lost',neither:'Both missed'}
let current=0,filter='all',positions={v144:0,full:0}
$('filters').innerHTML=Object.entries(types).map(([key,name])=>'<button data-filter="'+key+'">'+(key!=='all'?'<i class="'+key+'"></i>':'')+name+' · '+cases.filter(r=>key==='all'||pair(r)===key).length+'</button>').join('')
$('grid').innerHTML=cases.map((r,i)=>(r.case===0?'<b>'+pretty(r.split)+'</b>':'')+'<button data-pair="'+i+'" aria-label="'+label(r)+' · '+types[pair(r)]+'" class="'+pair(r)+'">'+String(r.case).padStart(2,'0')+'</button>').join('')
$('trial').innerHTML=options(cases,label)
const grid=[...document.querySelectorAll('[data-pair]')]
const filters=[...document.querySelectorAll('[data-filter]')]
function allowed(i){return filter==='all'||filter===pair(cases[i])}
function highlight(){
 if(!allowed(current))filter='all'
 filters.forEach(e=>e.setAttribute('aria-pressed',filter===e.dataset.filter))
 grid.forEach((e,i)=>{e.setAttribute('aria-pressed',i===current);e.disabled=!allowed(i);$('trial').options[i].disabled=e.disabled})
}
filters.forEach(e=>{
 e.disabled=!cases.some(r=>e.dataset.filter==='all'||e.dataset.filter===pair(r))
 e.onclick=()=>{filter=e.dataset.filter;open(cases.findIndex((_,i)=>allowed(i)))}
})
const keys=['v144','full']
const display=k=>k==='full'?'V148':'V144'
const stroke=()=>+$('stroke').value
const arm=()=>$('side').value
const action=k=>cases[current][k].actions[stroke()]
const point=k=>action(k)?.steps[positions[k]]
function draw(k){
 const c=cases[current],v=c[k],s=action(k),last=s||v.actions.at(-1)
 const active=arm()===k, [tick,pose,tcp,drift]=point(k)||last.steps.at(-1)
 const x=n=>n-260,y=n=>205-n
 let art='<rect width="500" height="410" fill="#111f35"/>'
 for(let i=0;i<=500;i+=25)art+=seg(i,0,i,410,'#1e304b')
 for(let i=0;i<410;i+=25)art+=seg(0,i,500,i,'#1e304b')
 const circle=(p,r,color,fill='none')=>'<circle cx="'+x(p[0])+'" cy="'+y(p[1])+'" r="'+r+'" stroke="'+color+'" stroke-width="2" fill="'+fill+'"/>'
 for(const item of v.actions.slice(0,stroke()+1)){
   art+='<polyline stroke="#ffaf6f" stroke-width="1.7" fill="none" points="'+item.steps.filter(z=>z[0]<=tick).map(z=>x(z[1][0][0])+','+y(z[1][0][1])).join(' ')+'"/>'
 }
 for(const [i,[px,py,xx,xy,yx,yy]] of pose.entries()){
   art+='<g transform="matrix('+[xx,-yx,-xy,yy,x(px),y(py)].join(' ')+')">'
   for(const cell of data.scenes[c.split][i]) art+='<rect x="'+(cell[0]-12.6)+'" y="'+(-cell[1]-12.6)+'" rx="3" width="25.2" height="25.2" fill="'+(i?'#709bea':'#ff9d5c')+'"/>'
   art+='</g>'
 }
 art+=circle(v.goal,10,'#6cfac3')+circle(v.goal,2,'#6cfac3','#6cfac3')
 if(s)art+=seg(x(s.target[0]),y(s.target[1]),x(s.target[2]),y(s.target[3]),'#fff','5 4')+circle(tcp,5,'#101c30','#fff')
 const budget=s?.budget
 const badge=budget?' · '+budget.width+' × '+budget.lanes+' GPU'+(budget.truncated?' · depth capped':''):''
 const line=s?'Tick '+tick+' · drift '+num(drift)+' mm<br>Plan '+num(v.ms[stroke()])+' ms'+badge:'Stopped after '+v.actions.length+' pushes · final pose'
 return '<article class="'+(active?'on':'')+'"><p><b>'+display(k)+' · '+(v.passed?'Pass':'Miss')+'</b><br>Goal error '+num(v.final)+' mm · peak drift '+num(v.peak)+' mm</p><svg viewBox="0 0 500 410" role="img" aria-label="'+display(k)+' top view of '+label(c)+'">'+art+'</svg><p>'+line+'</p></article>'
}
function refresh(){
 $('maps').innerHTML=keys.map(draw).join('')
 const k=arm(),s=action(k),p=point(k)
 $('sample').max=s.steps.length-1
 $('sample').value=positions[k]
 $('time').textContent=display(k)+' · Tick '+p[0]+' · '+Math.round((p[0]-s.start)*1000/240)+' ms from push onset'
 const e=p[4]
 const title=label(cases[current])+' · '+display(k)+' · Push '+(stroke()+1)+' · '
 let summary=title+'Neighbor drift '+num(p[3])+' mm · pair impulse over stroke '+num(s.impulse*1000)+' mN s'
 if(e){
   summary+='<br>RGB-D drift '+num(e[0])+' mm · V141 forecast '+num(e[1])+' mm'
   if(k==='full')summary+=' · V147 forecast '+num(e[2])+' mm<br><strong>Side change '+num(e[3])+' mm · extra trim '+num(e[4])+' mm</strong>'
   summary+=' · total trim '+num(e[5])+' mm'
 }else summary+='<br>No new visual feedback at this sample.'
 $('readout').innerHTML=summary
 $('event').disabled=!s.steps.some(correction)
}
function correction(p){return p[4]&&(Math.abs(p[4][3])>.0001||p[4][5]>.0001)}
function move(t){
 const steps=action(arm()).steps
 positions[arm()]=steps.reduce((j,v,i)=>Math.abs(v[0]-t)<Math.abs(steps[j][0]-t)?i:j,0)
 refresh()
}
function select(t){
 for(const [i,k] of keys.slice().reverse().entries()){
  const s=action(k)
  $('side').options[i].disabled=!s
  if(!s){positions[k]=0;continue}
  const q=s.steps.findIndex(correction)
  positions[k]=q>=0?q:s.steps.findIndex(p=>p[0]===s.hit)
 }
 if(!action(arm()))$('side').value=keys.find(k=>action(k))
 if(t!==undefined)move(t)
 else refresh()
}
function open(i,push,t){
 current=i
 highlight()
 $('trial').value=i
 const c=cases[i],n=Math.max(...keys.map(k=>c[k].actions.length))
 $('stroke').innerHTML=options(Array(n).fill(0),(_,j)=>j===0?'1 · probe':String(j+1))
 $('stroke').value=push>=1&&push<=n?push-1:Math.min(1,n-1)
 $('side').value='full'
 select(t)
}
grid.forEach((b,i)=>b.onclick=()=>open(i))
$('next').onclick=()=>{let j=current;do{j=(j+1)%cases.length}while(!allowed(j));open(j)}
$('trial').onchange=()=>open(+$('trial').value)
$('stroke').onchange=()=>select()
$('side').onchange=refresh
$('sample').oninput=()=>{positions[arm()]=+$('sample').value;refresh()}
$('peak').onclick=()=>move(action(arm()).peak)
$('contact').onclick=()=>move(action(arm()).hit)
$('event').onclick=()=>{
 const steps=action(arm()).steps
 let i=positions[arm()]
 for(let j=1;j<=steps.length;j++){const v=steps[(i+j)%steps.length];if(correction(v)){move(v[0]);break}}
}
const first=data.films.early
let index=cases.findIndex(c=>id(c)===arg.get('layout'))
if(index>=0)open(index,Number(arg.get('push')))
else open(cases.findIndex(c=>id(c)===id(first)),first.push,first.tick)
})()
