'use strict'
;(()=>{
const data=window.STEADY156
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
const a=paired.v148,b=paired.full
const spin=data.rotation[3],diff=paired.changes.v148
const pct=n=>num(n*100/108)+'%'
$('findings').innerHTML=[
 ['V156 joint success',pct(b.successes),b.successes+'/108 · V148 '+pct(a.successes)],
 ['V156 planning P95',num(b.p95_ms)+' ms',b.calls+' calls · V148 '+num(a.p95_ms)+' ms'],
 ['V155 four-step rotation',num(spin.after)+'°',spin.n+' sequences · V150 '+num(spin.before)+'°']
].map(([title,value,detail])=>'<div><span>'+title+'</span><strong>'+value+'</strong><small>'+detail+'</small></div>').join('')
$('gain').textContent='Both policies passed '+diff.both+' layouts. V156 gained '+diff.gained+' '+(diff.gained===1?'pass':'passes')+' and lost '+diff.lost+'. Neither policy passed the other '+diff.neither+'. The 95% paired bootstrap interval for the change in success rate spans '+paired.gain_ci_pp.map(num).join(' to ')+' percentage points.'
tbl('pairs',['Scene','V148','V156','Breaches¹'],[...Object.entries(paired.families),['overall',paired]].map(([name,r])=>[pretty(name),r.v148.successes+'/'+r.full.layouts,r.full.successes+'/'+r.full.layouts,r.v148.breaches+' → '+r.full.breaches]))
tbl('spin',['Pushes','Sequences','V150','V155'],data.rotation.map((r,i)=>[i+1,r.n,num(r.before)+'°',num(r.after)+'°']))
$('spinNote').textContent='¹ Neighbor limit exceeded, V148 → V156. A sequence is eligible only when all commands were executed. The four-step mean has a 95% interval of '+spin.after_ci95.map(num).join('° to ')+'°. '+spin.below_10_deg+' of '+spin.n+' final errors were below 10°.'
tbl('controls',['Variant','Passes','Breaches','P95 (ms)'],Object.entries({full:'Full V156',twin:'Full repeat',v152:'Earlier V152',nonoise:'V149 vision',nojoint:'No joint correction',norl:'V148 returns',unbounded:'Relaxed updates',nospin:'V150 rotation'}).map(([k,title])=>[title,ablate[k].successes+'/12',ablate[k].breaches,num(ablate[k].p95_ms)]))
const credit=data.credit.all
tbl('credit',['Push','Valid','Above margin','Repriced','Choices changed'],
 [2,3].map(k=>[k,credit[k].valid,credit[k].margin,credit[k].repriced,credit[k].reranked]))
$('creditNote').textContent='The arm executed '+credit[2].issued+' second pushes and '+credit[3].issued+' third pushes. Of those, '+credit[2].issued_update+' and '+credit[3].issued_update+' respectively carried a nonzero learned value update. Other terms, including visual feedback and rotation risk, can still change an execution.'
const twin=ablate.repeat
$('twin').textContent='The same closed-loop policy was run twice per layout, each time with a fresh RGB-D stream. The two runs matched on '+twin.camera+' complete image streams, '+twin.commands+' command histories, '+twin.physical+' physical trajectories and '+twin.success+' pass or fail outcomes. The 12 layouts are a diagnostic sample.'
$('gate').textContent='Qualification on 24 other layouts gave '+gate.v148.successes+' passes for V148 and '+gate.full.successes+' for V156. '+(data.release.default==='full'?'V156 passed all release checks.':'V46 remains the default. The release requires at least 82 passes, a gain over V148, no extra breaches, planning P95 under 80 ms and stable four-step accuracy, among other checks.')
const options=(a,fn)=>a.map((v,i)=>'<option value="'+i+'">'+fn(v,i)+'</option>').join('')
const films=[...document.querySelectorAll('[data-film]')]
function film(k){
 const r=data.films[k],movie=$('movie')
 for(const el of films)el.setAttribute('aria-pressed',el.dataset.film===k)
 movie.pause()
 movie.poster='v156-'+k+'.png'
 movie.src='v156-'+k+'.mp4'
 $('caption').textContent=k==='studio'?'Four independent scenes · Franka, first V156 trial in each family.':label(r)+' · Push '+r.push+' · V156 finished '+num(r.full.final_mm)+' mm from goal with '+num(r.full.peak_mm)+' mm peak drift.'
 $('jump').hidden=k==='studio'
 $('jump').onclick=()=>{const index=data.cases.findIndex(c=>id(c)===id(r));if(index>=0)open(index,r.push,r.tick)}
}
films.forEach(btn=>btn.onclick=()=>film(btn.dataset.film))
film(films.some(btn=>btn.dataset.film===arg.get('film'))?arg.get('film'):'joint')

const forks=data.forks
const gap=r=>Math.abs(r.streams[0].return_value-r.streams[1].return_value)
const best=forks.reduce((j,r,i)=>gap(r)>gap(forks[j])?i:j,0)
const colors=['#ffac79','#65e8dc']
const names=['Nominal','Alternative']
$('fork').innerHTML=options(forks,r=>label(r)+' / push '+r.push+(r.holdout?' · held out':' · train'))
const seg=(x,y,u,v,color,dash='')=>'<line x1="'+x+'" x2="'+u+'" y1="'+y+'" y2="'+v+'" stroke="'+color+'" stroke-dasharray="'+dash+'" vector-effect="non-scaling-stroke"/>'
const text=(x,y,s)=>'<text x="'+x+'" y="'+y+'" fill="#d5deec" font-family="monospace" font-size="13">'+s+'</text>'
function chart(){
 const row=forks[+$('fork').value],metric=$('metric').value,lines=row.streams
 const limit=metric==='err'?10:20,n=+$('cursor').max,t=+$('cursor').value
 const top=4*Math.ceil(Math.max(limit*1.2,...lines.flatMap(l=>l[metric]))/4)
 const w=Math.max(280,$('plot').parentElement.clientWidth-46),h=246
 const x=i=>43+(w-60)*i/n,y=v=>h-29-(h-55)*v/top
 let art=text(6,13,'mm')
 for(let j=0;j<=4;j++){
   art+=seg(x(0),y(top*j/4),x(n),y(top*j/4),'#3a4962')+text(6,y(top*j/4)+4,top*j/4)
   art+=text(x(n*j/4)-(j===4?28:13),h-6,(n*j/960).toFixed(1)+'s')
 }
 art+=seg(x(0),y(limit),x(n),y(limit),'#dbe4ff','6 5')+seg(x(t),16,x(t),h-29,'#fff','3 3')
 let detail=''
 lines.forEach((line,i)=>{
  const values=line[metric],k=line.t.reduce((a,v,k)=>v<=t?k:a,0)
  art+='<path fill="none" stroke-width="2.6" stroke="'+colors[i]+'" d="M'+values.map((v,j)=>x(line.t[j]).toFixed(2)+' '+y(v).toFixed(2)).join('L')+'"/>'
  art+='<circle r="4" fill="'+colors[i]+'" cx="'+x(line.t[k])+'" cy="'+y(values[k])+'"/>'
  detail+='<div><i style="background:'+colors[i]+'"></i>'+names[i]+(t>=line.t.at(-1)?' · end':'')+'<b>'+num(values[k])+' mm</b></div>'
 })
 $('plot').setAttribute('viewBox','0 0 '+w+' '+h)
 $('plot').innerHTML=art
 $('legend').innerHTML=detail
 $('tick').textContent=num(t/240)+' s'
}
function branch(i){
 $('fork').value=i
 const row=forks[i],arms=row.streams
 $('cursor').max=Math.max(...arms.map(l=>l.t.at(-1)))
 $('cursor').value=$('cursor').max
 tbl('choices',['Push '+row.push,'Goal mm','Peak mm','Return','Result'],arms.map((s,j)=>[names[j],num(s.final_mm),num(s.peak_mm),s.return_value.toFixed(3),s.success?'Pass':'Miss']))
 $('actor').textContent='On this '+(row.holdout?'held-out':'training')+' pair, the conservative two-action rule picks the '+names[row.pick].toLowerCase()+' command. The predicted return difference is '+row.gain.toFixed(3)+' with bootstrap SD '+row.sd.toFixed(3)+'. The commands differ by '+num(row.distance)+' mm across their four start and end coordinates. Online MPC also checks geometry and contact risk.'
 chart()
}
$('fork').onchange=()=>branch(+$('fork').value)
$('metric').onchange=chart
$('worst').onclick=()=>branch(best)
$('cursor').oninput=chart
window.addEventListener('resize',chart)
const requested=forks.findIndex(c=>id(c)+'-'+c.push===arg.get('fork'))
branch(requested<0?best:requested)

const severe=data.tails,tail=severe.rows[0]
$('tail').innerHTML=severe.above_30+' errors above 30° account for '+num(100*severe.fraction_of_error)+'% of summed error. The largest was <a href="steady.html?layout='+id(tail)+'&amp;push=2#trials">'+label(tail)+'</a>. It reached '+num(tail.error_deg)+'° after four pushes. Its first prediction missed by '+num(tail.errors_by_horizon[0])+'°.'
tbl('reversals',['Pushes','Observed','Expected','V150 Brier','V155 Brier'],
 data.reversals.map((r,i)=>[i+1,r.reversal+'/'+r.windows,num(r.reversal_expected),
 r.reversal_brier.first.toFixed(4),r.reversal_brier.second.toFixed(4)]))
$('refresh').textContent='Reversal scores improved slightly while the four-step orientation error grew. Restarting the forecast with observations after push three reduced the remaining two-step error to '+num(data.refresh.by_start[2].mean_deg)+'° on the same '+data.refresh.layouts+' layouts. This is a shorter forecast.'
const observations=data.sensing
tbl('vision',['Phase','Visible','Missing','Raw mm','Filtered mm'],['pre','servo'].map((k,i)=>{
 const r=observations[k]
 return [i?'Push + lift':'Descent',r.visible,r.missing,r.raw.mean_mm.toFixed(3),r.filtered.mean_mm.toFixed(3)]
}))
$('noise').textContent='Mean XY distance on visible object observations from the V156 trials. Both estimates use the same exposures. Hidden bodies stay hidden. P95 during pushing and lifting changed from '+observations.servo.raw.p95_mm.toFixed(3)+' to '+observations.servo.filtered.p95_mm.toFixed(3)+' mm. The controller changed travel or steering on '+b.effects.joint+' strokes.'

const cases=data.cases
const rankName=m=>m==='full'?'V156':'V148'
const checks=data.routes
const metric=(n,t)=>'<div><b>'+n+'</b>'+t+'</div>'
$('routeStats').innerHTML=metric(b.successes+'/108','V156 on every layout')+metric(checks.paired.metrics.successes+'/108','Selected before the pair')+metric(checks.deploy.metrics.successes+'/12','Single-controller check')
tbl('injection',['High ID','In control','Result','Next'],data.drill.route.map((row,i)=>[
 String(data.drill.history[i]).padStart(3,'0'),rankName(row.chosen),
 row.breach?'Breach':row.success?'Pass':'Miss',row.rollback?'<strong>↪ V148</strong>':rankName(row.next)
]))
const sceneList=Object.keys(data.gate)
$('routeTabs').innerHTML=sceneList.map(s=>'<button data-scene="'+s+'">'+pretty(s)+'</button>').join('')
function route(scene){
 const rule=data.gate[scene],r=checks.paired.scenes[scene],single=checks.deploy.scenes[scene]
 const buttons=[...document.querySelectorAll('[data-scene]')]
 buttons.forEach(b=>b.setAttribute('aria-pressed',b.dataset.scene===scene))
 const lost=rule.lost
 const why=[]
 if(lost)why.push('lost an earlier pass')
 if(rule.candidate.passes<4)why.push('passed fewer than four')
 if(rule.candidate.p95_ms>=80)why.push('missed the 80 ms limit')
 if(rule.candidate.breaches>rule.baseline.breaches)why.push('had more breaches')
 if(!rule.wins&&rule.candidate.breaches>=rule.baseline.breaches)why.push('gained no passes or safety advantage')
 $('reason').textContent=pretty(scene)+' started on '+rankName(r.start)+'. V148 passed '+rule.baseline.passes+'/6 and V156 passed '+rule.candidate.passes+'/6 with P95 '+num(rule.candidate.p95_ms)+' ms. '+(why.length?'V156 '+why.join(' and ')+'.':'V156 qualified for a provisional trial.')
 $('strip').innerHTML=r.rows.map(row=>'<button class="'+(row.success?(row.chosen==='full'?'alt':''):'miss')+'" data-case="'+row.case+'" aria-label="'+pretty(scene)+' '+row.case+' '+rankName(row.chosen)+' '+(row.success?'passed':'missed')+'"><small>'+String(row.case).padStart(2,'0')+'</small>'+(row.chosen==='full'?'B':'A')+(row.success?' ✓':' ×')+'</button>').join('')
 for(const btn of $('strip').children)btn.onclick=()=>{
    const j=cases.findIndex(c=>c.split===scene&&c.case===+btn.dataset.case)
    open(j)
    $('trials').scrollIntoView()
 }
 const explain=(title,a)=>{
   const changed=a.rows.find(q=>q.rollback)
   return title+' · '+a.rows.filter(q=>q.success).length+'/'+a.rows.length+' passed. '+(changed?'Control returned to V148 after layout '+String(changed.case).padStart(3,'0')+'.':'No rollback was triggered.')
 }
 $('revoke').textContent=explain('Selected pairs',r)+' '+explain('Single-controller trials',single)+' Permanent controller for this scene · '+data.release.scenes[scene].toUpperCase()+'.'
}
document.querySelectorAll('[data-scene]').forEach(b=>b.onclick=()=>route(b.dataset.scene))
route(sceneList.includes(arg.get('scene'))?arg.get('scene'):'high')
const pair=c=>c.full.passed?(c.v148.passed?'both':'gained'):(c.v148.passed?'lost':'neither')
const types={all:'All',both:'Both passed',gained:'Gained',lost:'Lost',neither:'Both missed'}
let current=0,filter='all',positions={v148:0,full:0}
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
const keys=['v148','full']
const display=k=>k==='full'?'V156':'V148'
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
   summary+=' · V147 forecast '+num(e[2])+' mm<br><strong>Side change '+num(e[3])+' mm · extra trim '+num(e[4])+' mm</strong>'
   summary+=' · total trim '+num(e[5])+' mm'
   if(k==='full'){
     summary+='<br><strong>Joint correction · forward '+num(e[6])+' mm · left '+num(e[7])+' mm</strong>'
     summary+='<br>Largest XY estimate shift '+num(e[8])+' mm · uncertainty '+num(e[9])+' mm · hidden bodies '+e[10]
   }
 }else summary+='<br>No new visual feedback at this sample.'
 if(s.risk){
   const r=s.risk
   summary+='<br>At selection · risk fee '+num(r.fee)+' mm · value change '+r.branch.toFixed(3)
   summary+='<br>V155 within-push reversal risk '+num(100*r.reverse)+'% · value SD '+r.uncertainty.toFixed(3)
   summary+='<br>V150 momentum probabilities · '+r.mass.map(v=>num(100*v)+'%').join(' / ')
   summary+='<div class="hyp" aria-hidden="true">'+r.mass.map((v,i)=>'<span style="width:'+v*100+'%;background:'+['#a5c1ff','#dce3f0','#ffac79'][i]+'"></span>').join('')+'</div>'
 }
 $('readout').innerHTML=summary
 $('event').disabled=!s.steps.some(p=>correction(p))
}
function correction(p,k=arm()){return p[4]&&(Math.abs(p[4][6])+Math.abs(p[4][7])>.0001||p[4][5]>.0001||k!=='full'&&Math.abs(p[4][3])>.0001)}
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
  const q=s.steps.findIndex(p=>correction(p,k))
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
const first=data.films.joint
let index=cases.findIndex(c=>id(c)===arg.get('layout'))
if(index>=0)open(index,Number(arg.get('push')))
else open(cases.findIndex(c=>id(c)===id(first)),first.push,first.tick)
})()
