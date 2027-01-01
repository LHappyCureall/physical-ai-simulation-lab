'use strict'
;(()=>{
const data=window.PULSE172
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
 ['V172 joint success',pct(b.successes),b.successes+'/108 · V148 '+pct(a.successes)],
 ['V172 planning P95',num(b.p95_ms)+' ms',b.calls+' calls · V148 '+num(a.p95_ms)+' ms'],
 ['V171 four-step rotation',num(spin.after)+'°',spin.n+' sequences · V167 '+num(spin.before)+'°']
].map(([title,value,detail])=>'<div><span>'+title+'</span><strong>'+value+'</strong><small>'+detail+'</small></div>').join('')
$('gain').textContent='Both policies passed '+diff.both+' layouts. V172 gained '+diff.gained+' '+(diff.gained===1?'pass':'passes')+' and lost '+diff.lost+'. Neither policy passed the other '+diff.neither+'. The 95% paired bootstrap interval for the change in success rate spans '+paired.gain_ci_pp.map(num).join(' to ')+' percentage points.'
$('gain').textContent+=' Against V168, the new policy gained '+paired.changes.v168.gained+' passes and lost '+paired.changes.v168.lost+'. Its paired interval spans '+paired.previous_ci_pp.map(num).join(' to ')+' points.'
$('latencies').textContent='Planning P95 by scene in ms · '+Object.entries(paired.families).map(([k,v])=>pretty(k)+' '+num(v.full.p95_ms)).join(' · ')
$('stopCounts').textContent='The new velocity cap intervened on '+data.effects.braked+' of 108 independent trials. The second-push scheduler moved '+data.effects.moved+' exposures. See the controlled replays above to separate braking from other changes.'
tbl('pairs',['Scene','V148','V168','V172','Breaches¹'],[...Object.entries(paired.families),['overall',paired]].map(([name,r])=>[pretty(name),r.v148.successes,r.v168.successes,r.full.successes,r.v148.breaches+' / '+r.v168.breaches+' / '+r.full.breaches]))
tbl('spin',['Pushes','Sequences','V167','V171'],data.rotation.map((r,i)=>[i+1,r.n,num(r.before)+'°',num(r.after)+'°']))
$('spinNote').textContent='¹ Passes per 27 layouts in each scene. Breaches in V148 / V168 / V172 order. A sequence is eligible only when all commands were executed. The four-step mean has a 95% interval of '+spin.after_ci95.map(num).join('° to ')+'°. '+spin.below_10_deg+' of '+spin.n+' final errors were below 10°.'
tbl('controls',['Variant','Passes','Breaches','P95 (ms)'],Object.entries({full:'Full V172',twin:'Full repeat',v168:'Earlier V168',norepeat:'Single-run learner',nostop:'Without braking',norl:'V148 returns',noclock:'Midpoint timing',nospin:'V167 trigger & rotation'}).map(([k,title])=>[title,ablate[k].successes+'/12',ablate[k].breaches,num(ablate[k].p95_ms)]))
const twin=ablate.repeat
$('twin').textContent='The same closed-loop policy was run twice per layout, each time with a fresh RGB-D stream. The two runs matched on '+twin.camera+' complete image streams, '+twin.commands+' command histories, '+twin.physical+' physical trajectories and '+twin.success+' pass or fail outcomes. The 12 layouts are a diagnostic sample.'
$('gate').textContent='Qualification on 24 other layouts gave '+gate.v148.successes+' passes for V148 and '+gate.full.successes+' for V172. '+(data.release.default==='full'?'V172 passed all release checks.':'V46 remains the default. The release requires at least 82 passes, a gain over V148, no extra breaches, planning P95 under 80 ms and stable four-step accuracy, among other checks.')
const options=(a,fn)=>a.map((v,i)=>'<option value="'+i+'">'+fn(v,i)+'</option>').join('')
const films=[...document.querySelectorAll('[data-film]')]
function film(k){
 const r=data.films[k],movie=$('movie')
 for(const el of films)el.setAttribute('aria-pressed',el.dataset.film===k)
 movie.pause()
 movie.poster='v172-'+k+'.png'
 movie.src='v172-'+k+'.mp4'
 $('caption').textContent=k==='studio'?'Four independent scenes · Franka, first V172 trial in each family.':label(r)+' · Push '+r.push+' · V172 finished '+num(r.full.final_mm)+' mm from goal with '+num(r.full.peak_mm)+' mm peak drift.'
 $('jump').hidden=k==='studio'
 $('jump').onclick=()=>{const index=data.cases.findIndex(c=>id(c)===id(r));if(index>=0)open(index,r.push,r.tick)}
}
films.forEach(btn=>btn.onclick=()=>film(btn.dataset.film))
film(films.some(btn=>btn.dataset.film===arg.get('film'))?arg.get('film'):'brake')

const forks=data.forks
const gap=r=>Math.abs(r.streams[0].return_value-r.streams[1].return_value)
const best=forks.reduce((j,r,i)=>gap(r)>gap(forks[j])?i:j,0)
const colors=['#ffac79','#65e8dc']
const names=['Nominal','Alternative']
$('fork').innerHTML=options(forks,r=>label(r)+(r.repeat?' · repeat':'')+' · '+r.stage)
const seg=(x,y,u,v,color,dash='')=>'<line x1="'+x+'" x2="'+u+'" y1="'+y+'" y2="'+v+'" stroke="'+color+'" stroke-dasharray="'+dash+'" vector-effect="non-scaling-stroke"/>'
const text=(x,y,s)=>'<text x="'+x+'" y="'+y+'" fill="#d5deec" font-family="monospace" font-size="13">'+s+'</text>'
const svgFrame=(node,w,h,art)=>{
 node.setAttribute('viewBox','0 0 '+w+' '+h)
 node.innerHTML=art
}
const stops=data.isolation
$('stops').innerHTML=options(stops,r=>label(r)+' · Push '+r.push)
function stopCurve(){
 const r=stops[+$('stops').value],key=$('quantity').value
 const items=[r.original,r.limited],limit=key==='gap'?10:20,n=r.original.gap.length-1
 const high=Math.ceil(Math.max(limit,...items.flatMap(a=>a[key]))/5)*5+5
 $('sampleStop').max=n
 const i=+$('sampleStop').value
 const w=Math.max(272,$('curve').parentElement.clientWidth-52),h=248
 const x=t=>38+(w-56)*t/n,y=v=>h-30-(h-60)*v/high
 let g=text(6,14,'mm')+text(x(24)+3,15,'Brake')
 for(let j=0;j<=4;j++){
  const b=high*j/4
  g+=seg(x(0),y(b),x(n),y(b),'#38485f')+text(5,y(b)+4,Math.round(b*10)/10)
  g+=text(x(n*j/4)-(j===4?35:14),h-7,((n*j/4-24)/240).toFixed(2)+'s')
 }
 g+=seg(x(0),y(limit),x(n),y(limit),'#bdcce5','5 5')+seg(x(24),20,x(24),y(0),'#b4c8e8','4 4')
 for(const [j,k] of items.entries()){
  const path=k[key].map((v,t)=>x(t).toFixed(2)+' '+y(v).toFixed(2)).join('L')
  g+='<path fill="none" stroke="'+colors[j]+'" stroke-width="2.7" d="M'+path+'"/><circle r="4" fill="'+colors[j]+'" cx="'+x(i)+'" cy="'+y(k[key][i])+'"/>'
 }
 svgFrame($('curve'),w,h,g+seg(x(i),20,x(i),y(0),'#fff'))
 $('msStop').textContent=Math.round(1000*(i-24)/240)+' ms'
 $('stopRead').textContent=label(r)+' · Original '+num(items[0][key][i])+' mm · With brake '+num(items[1][key][i])+' mm'
 tbl('isolate',['At rest','Goal mm','Peak mm','Crossed limit'],items.map((a,j)=>[j?'Capped':'Original',num(a.final_mm),num(a.peak_mm),a.breach?'Yes':'No']))
}
$('stops').value=Math.max(0,stops.findIndex(r=>id(r)==='east-8'))
$('sampleStop').oninput=$('quantity').onchange=stopCurve
$('latch').onclick=()=>{$('sampleStop').value=24;stopCurve()}
$('end').onclick=()=>{$('sampleStop').value=$('sampleStop').max;stopCurve()}
$('stops').onchange=()=>{stopCurve();$('end').click()}
stopCurve()
$('end').click()
const cams=data.images
$('clocks').innerHTML=options(cams,label)
function timeline(){
 const r=cams[+$('clocks').value],a=[r.mid,r.timed],w=Math.max(272,$('timeline').parentElement.clientWidth-52),h=145
 const x=v=>12+(w-24)*v/160
 let g=''
 a.forEach((item,j)=>{
  const y=39+j*59
  g+=text(8,y-16,j?'Retimed':'Midpoints')+seg(x(0),y,x(160),y,'#7288ac')
  for(const t of item.local_ticks)g+='<circle cx="'+x(t)+'" cy="'+y+'" r="'+(w>500?4:2.5)+'" fill="'+colors[j]+'"/>'
 })
 for(let t=0;t<=144;t+=48)g+=text(x(t)-9,134,Math.round(t*1000/240)+'ms')
 a.forEach((v,j)=>{if(v.touch!=null)g+=seg(x(v.touch),26+j*59,x(v.touch),54+j*59,'white','4 4')})
 svgFrame($('timeline'),w,h,g)
 tbl('clockTable',['Clock','Frames','Wait ms','Goal mm','Peak mm'],a.map((item,j)=>[j?'Retimed':'Midpoint',item.samples,item.wait_ticks==null?'–':num(item.wait_ticks*1000/240),num(item.error_mm),num(item.peak_mm)]))
}
$('clocks').onchange=timeline
$('nextClock').onclick=()=>{$('clocks').value=(1+(+$('clocks').value))%cams.length;timeline()}
window.addEventListener('resize',()=>{stopCurve();timeline()})
timeline()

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
 $('other').disabled=repeatOf(row)<0
 $('cursor').max=Math.max(...arms.map(l=>l.t.at(-1)))
 $('cursor').value=$('cursor').max
 tbl('choices',['Push '+row.push,'Goal mm','Peak mm','Return','Result'],arms.map((s,j)=>[names[j],num(s.final_mm),num(s.peak_mm),s.return_value.toFixed(3),s.success?'Pass':'Miss']))
 tbl('stepValues',['Contact','Push','Along mm','Side mm','Peak mm'],arms.flatMap((r,j)=>r.steps.map(q=>[names[j],q.push,num(q.along_mm),num(q.side_mm),num(q.peak_mm)])))
 tbl('components',['Contact','First','Later','Terminal'],arms.map((r,j)=>[names[j],...r.parts.map(v=>v.toFixed(3))]))
 $('actor').textContent='On this '+({train:'training',holdout:'held-out',calibration:'calibration'}[row.stage])+' pair, the V172 two-action rule picks the '+names[row.pick].toLowerCase()+' command. The predicted return difference is '+row.gain.toFixed(3)+' with bootstrap SD '+row.sd.toFixed(3)+' and a margin of '+row.margin.toFixed(3)+'. The commands differ by '+num(row.distance)+' mm across their four start and end coordinates. Online MPC also checks geometry and contact risk.'
 chart()
}
$('fork').onchange=()=>branch(+$('fork').value)
$('metric').onchange=chart
$('worst').onclick=()=>branch(best)
const repeatOf=r=>forks.findIndex(v=>id(v)===id(r)&&r.repeat!==v.repeat)
$('other').onclick=()=>branch(repeatOf(forks[+$('fork').value]))
$('cursor').oninput=chart
window.addEventListener('resize',chart)
const requested=forks.findIndex(c=>id(c)+'-'+c.push===arg.get('fork'))
branch(requested<0?best:requested)

const pairedImpact=data.impact
const audit=pairedImpact.counts
const risk=pairedImpact.contacts
tbl('riskReport',['Group','Starts','Expected','Observed','Restricted'],[['All',risk.all],['High estimate',risk.high],...Object.entries(risk.by_family)].map(([name,row])=>[pretty(name),row.n,num(row.expected),row.observed,row.restricted]))
$('pathCount').textContent='Credit changed '+audit.repriced+' of '+audit.valid+' valid candidate costs. It reordered '+audit.reranked+' of '+audit.choices+' third decisions. '+audit.survived/2+' changes survived the approach. Repeated comparisons found '+audit.stable_wins+' consistently beneficial starts and '+audit.ever_lost+' with at least one loss.'
tbl('competition',['Rule for target candidates','Count'],Object.entries(pairedImpact.reasons).map(([k,v])=>[pretty(k),v]))
tbl('experts',['Policy','Servo updates','Joint requests'],['guard','damped','joint'].map(mode=>[pretty(mode),pairedImpact.experts[mode]||0,pairedImpact.active[mode]||0]))
const picked=pairedImpact.rows
$('actual').hidden=$('repHeading').hidden=$('repNote').hidden=$('repeatTest').hidden=!picked.length
const repeats=picked.filter(r=>r.repeat===0)
tbl('repeatTest',['Layout','Policy','Passes','Breaches'],repeats.flatMap(r=>{
 const all=picked.filter(x=>id(x)===id(r))
 return ['norl','full'].map(m=>[label(r),m==='full'?'Learned':'No update',
 all.filter(x=>x[m].success).length+'/'+all.length,all.filter(x=>x[m].breach).length])
}))
$('rerank').innerHTML=options(picked,r=>label(r)+' · Run '+(1+r.repeat)+' · '+(r.full.success===r.norl.success?'Same result':r.full.success?'Gained':'Lost'))
$('explain').textContent='V172 compares candidates using the learned return. The control arm restores the V148 return term on the same shortlist. All approach checks and vision updates remain active.'
function trace(j){
 if(!picked.length)return
 $('rerank').value=j
 const r=picked[j],items=[r.full,r.norl],c=['#65e8dc','#ffac79'],goal=r.full.goal
 const all=items.flatMap(a=>a.xy).concat([[goal[0]-12,goal[1]-12],[goal[0]+12,goal[1]+12]])
 const [X,Y]=[0,1].map(k=>all.map(p=>p[k]))
 const lo=Math.min(...X),hi=Math.max(...X),bottom=Math.min(...Y),top=Math.max(...Y)
 const w=Math.max(280,$('paths').parentElement.clientWidth-48),h=300
 const scale=Math.min((w-40)/(hi-lo),(h-96)/(top-bottom))
 const pt=p=>[w/2+(p[0]-(lo+hi)/2)*scale,h/2-(p[1]-(top+bottom)/2)*scale]
 const circle=(p,d,color,outline)=>'<circle cx="'+pt(p)[0]+'" cy="'+pt(p)[1]+'" r="'+d+'" fill="'+(outline?'none':color)+'" stroke="'+color+'" stroke-width="1.6" '+(outline?'stroke-dasharray="5 5"':'')+'/>'
 let art=text(5,15,label(r)+'  /  Target path')+circle(goal,scale*10,'#95a8cc',true)+circle(goal,2,'#d5e3ff')
 for(let i=1;i>=0;i--){
   const line=items[i].xy
   art+='<path d="M'+line.map(p=>pt(p).join(' ')).join(' L')+'" stroke="'+c[i]+'" stroke-width="3" fill="none" stroke-linecap="round" opacity=".9" />'
   art+=circle(line.at(-1),4,c[i])
 }
 art+=circle(items[0].xy[0],4,'#fff')+seg(5,h-24,5+scale*10,h-24,'#fff','')+text(5,h-6,'10 mm')
 $('paths').setAttribute('viewBox','0 0 '+w+' '+h)
 $('paths').innerHTML=art
 tbl('pathsTable',['Policy','Goal mm','Peak mm','Result'],items.map((a,i)=>[i?'No update':'Learned',num(a.final_mm),num(a.peak_mm),a.success?'Pass':'Miss']))
 $('observed').textContent=r.changed?'Both proposals reached the robot. The recorded third commands differed.':'The two proposals did not lead to distinct confirmed commands. This pair is excluded from the gain and loss counts.'
}
$('rerank').onchange=()=>trace(+$('rerank').value)
$('advance').onclick=()=>trace((+$('rerank').value+1)%picked.length)
window.addEventListener('resize',()=>trace(+$('rerank').value))
trace(Math.max(0,picked.findIndex(r=>r.changed&&r.full.success!==r.norl.success)))
const matched=picked.findIndex(r=>id(r)===arg.get('replay'))
if(matched>=0)trace(matched)

const severe=data.tails,tail=severe.rows[0]
$('tail').innerHTML=severe.above_30+' errors above 30° account for '+num(100*severe.fraction_of_error)+'% of summed error. The largest was <a href="pulse.html?layout='+id(tail)+'&amp;push=2#trials">'+label(tail)+'</a>. It reached '+num(tail.error_deg)+'° after four pushes. Its first prediction missed by '+num(tail.errors_by_horizon[0])+'°.'
tbl('reversals',['Horizon','Events','Requests','Detected','Brier'],
 data.reversals.map(({event:r},i)=>[i+1,r.observed+'/'+r.windows,r.requests,r.captured,r.brier.toFixed(4)]))
const adaptive=data.adaptive
const meanDeg=key=>num(adaptive.rows.reduce((total,row)=>total+row[key],0)/adaptive.layouts)
$('refresh').textContent='In an offline comparison, the event model requested one visual restart on '+adaptive.restarts+' of '+adaptive.layouts+' complete sequences. Including those left open-loop, the final mean error was '+meanDeg('adaptive_deg')+'°. A random restart with matching frequency and timing in each scene averaged '+meanDeg('matched_random_mean_deg')+'°. These forecasts can use later observations. The four-step score above uses none.'
tbl('extremeRows',['Layout','Open loop','After push','With restart'],adaptive.rows.filter(r=>r.open_deg>30).sort((a,b)=>b.open_deg-a.open_deg).map(r=>[
 '<a href="pulse.html?layout='+id(r)+'&amp;push='+(r.restart_after||2)+'#trials">'+label(r)+'</a>',
 num(r.open_deg)+'°',r.restart_after||'–',num(r.adaptive_deg)+'°']))
const hidden=data.rebuild
tbl('hiddenPose',['Measure','Last pose','Rebuilt','Rebuilt P95'],[['XY (mm)','xy_mm'],['Angle (°)','angle_deg']].map(([label,key])=>[label,num(hidden.hold[key].mean),num(hidden.bridge[key].mean),num(hidden.bridge[key].p95)]))
const use=pairedImpact.feedback
$('actuation').textContent=hidden.count+' hidden body observations. The safety guard signaled on '+use.shadow_brake+' exposures. V166 requested forward compensation on '+use.axes_forward_mm+' exposures, side compensation on '+use.axes_left_mm+' and both on '+use.both+'.'
const observations=data.sensing
tbl('vision',['Phase','Visible','Missing','Raw mm','Filtered mm'],['pre','servo'].map((k,i)=>{
 const r=observations[k]
 return [i?'Push + lift':'Descent',r.visible,r.missing,r.raw.mean_mm.toFixed(3),r.filtered.mean_mm.toFixed(3)]
}))
$('noise').textContent='Mean XY distance on visible object observations from the V172 trials. Both estimates use the same exposures. Occluded objects are scored separately. P95 during pushing and lifting changed from '+observations.servo.raw.p95_mm.toFixed(3)+' to '+observations.servo.filtered.p95_mm.toFixed(3)+' mm. The inherited correction fired on '+b.effects.joint+' strokes. V166 added adjustments on '+b.effects.axes+' strokes.'

const cases=data.cases
const avoided=cases.filter(c=>c.v168.peak>20 && c.full.peak<=20)
tbl('saves',['Layout','V168 mm','V172 mm','Brake','V172'],avoided.map(c=>{
 const stopped=c.full.actions.findIndex(a=>Object.values(a.risk?.brake||{}).some(v=>v[1]))
 const push=stopped>=0?stopped+1:2
 return ['<a href="pulse.html?layout='+id(c)+'&amp;compare=v168&amp;push='+push+'#trials">'+label(c)+'</a>',num(c.v168.peak),num(c.full.peak),stopped<0?'–':'Push '+push,c.full.passed?'Pass':'Miss']
}))
const exposureRows=sceneListForFrames()
function sceneListForFrames(){
 return Object.keys(data.scenes).map(scene=>{
  const rows=cases.filter(c=>c.split===scene).flatMap(c=>c.full.actions.map(a=>a.risk)).filter(Boolean)
  return [pretty(scene),rows.length,rows.filter(r=>r.requested).length,rows.filter(r=>r.extra.length).length,rows.reduce((n,r)=>n+r.extra.length,0)]
 })
}
tbl('cameras',['Scene','Strokes','Triggers','Refreshed','Extra images'],exposureRows)
$('exposures').textContent='Before each post-probe push, V171 estimates the probability of a large turn or a large V159 orientation error. A trigger inserts RGB-D frames between scheduled samples during contact and early lift. The counts here are from the 108 independent V172 trials.'
const rankName=m=>m==='full'?'V172':'V148'
const checks=data.routes
const metric=(n,t)=>'<div><b>'+n+'</b>'+t+'</div>'
$('routeStats').innerHTML=metric(b.successes+'/108','V172 on every layout')+metric(checks.paired.metrics.successes+'/108','Selected before the pair')+metric(checks.deploy.metrics.successes+'/12','Single-controller check')
const sceneList=Object.keys(data.gate)
$('routeTabs').innerHTML=sceneList.map(s=>'<button data-scene="'+s+'">'+pretty(s)+'</button>').join('')
function route(scene){
 const rule=data.gate[scene],r=checks.paired.scenes[scene],single=checks.deploy.scenes[scene]
 const buttons=[...document.querySelectorAll('[data-scene]')]
 buttons.forEach(b=>b.setAttribute('aria-pressed',b.dataset.scene===scene))
 const lost=rule.lost
 const why=[]
 if(!rule.retained)why.push('failed the historical retention check')
 if(lost)why.push('lost an earlier pass')
 if(rule.candidate.passes<4)why.push('passed fewer than four')
 if(rule.candidate.p95_ms>=80)why.push('missed the 80 ms limit')
 if(rule.candidate.breaches>rule.baseline.breaches)why.push('had more breaches')
 if(!rule.wins&&rule.candidate.breaches>=rule.baseline.breaches)why.push('gained no passes or safety advantage')
 $('reason').textContent=pretty(scene)+' started on '+rankName(r.start)+'. V148 passed '+rule.baseline.passes+'/6 and V172 passed '+rule.candidate.passes+'/6 with P95 '+num(rule.candidate.p95_ms)+' ms. '+(why.length?'V172 '+why.join(' and ')+'.':'V172 qualified for a provisional trial.')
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
let current=0,filter='all',positions={v148:0,v168:0,full:0}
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
const display=k=>k==='full'?'V172':k.toUpperCase()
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
   if(r.extra.includes(p[0]-s.start))summary+='<br><strong>Extra RGB-D exposure triggered by V171</strong>'
   const stop=r.brake[p[0]-s.start]
   if(stop){
     if(stop[0])summary+='<br><strong>V170 retimed exposure</strong>'
     summary+='<br>Neighbor '+stop[2]+' projected drift '+num(stop[3])+' mm'+(stop[1]?' · forward speed cap active':'')
   }
   summary+='<br>Event trigger threshold '+num(100*r.threshold)+'%'
   const u=r.servo[p[0]-s.start]
   if(u){
     summary+='<br><strong>V166 extra forward '+num(u[0])+' mm · left '+num(u[1])+' mm</strong>'
     if(u[2])summary+='<br>Hidden poses '+u[2]+' · max inferred motion '+num(u[3])+' mm · hidden neighbor drift '+num(u[4])+' mm'+(u[5]?' · guard active':'')
   }
   summary+='<br>V167 memory · event risk '+num(r.memory[1]*100)+'% · yaw correction '+num(r.memory[2])+'°'
   if(r.decision!=='outside')summary+='<br>V172 '+r.decision+' · first / later / terminal '+r.pieces.map(v=>v.toFixed(3)).join(' / ')
   summary+='<br>At selection · risk fee '+num(r.fee)+' mm · value change '+r.branch.toFixed(3)
   summary+='<br>Return advantage '+r.advantage.toFixed(3)+' · confidence margin '+r.margin.toFixed(3)
   summary+='<br>Feedback policies · '+([...new Set(r.feedback)].join(' → ')||'no updates')+' · visual spread '+num(r.visual)+'°'
   summary+='<br>Extreme event '+num(100*r.score)+'% · '+r.extra.length+' extra images · contact risk '+(r.contact===null?'not scored':num(100*r.contact)+'%')
   summary+='<br>V159 within-push reversal risk '+num(100*r.reverse)+'% · value SD '+r.uncertainty.toFixed(3)
   summary+='<br>V150 momentum probabilities · '+r.mass.map(v=>num(100*v)+'%').join(' / ')
   summary+='<div class="hyp" aria-hidden="true">'+r.mass.map((v,i)=>'<span style="width:'+v*100+'%;background:'+['#a5c1ff','#dce3f0','#ffac79'][i]+'"></span>').join('')+'</div>'
 }
 $('readout').innerHTML=summary
 for(const key of ['axes','bridge','cap'])$(key).disabled=!special(s,key).length
 $('extra').disabled=!s.risk?.extra.length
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
$('extra').onclick=()=>{
 const s=action(arm()),tick=s.steps[positions[arm()]][0]-s.start
 move(s.start+(s.risk.extra.find(t=>t>tick)??s.risk.extra[0]))
}
function special(s,key){
 if(key==='cap')return Object.entries(s.risk?.brake||{}).filter(([,v])=>v[1]).map(([t])=>s.start+Number(t))
 return Object.entries(s.risk?.servo||{}).filter(([,r])=>key==='bridge'?r[2]:r[0]||r[1]).map(([t])=>s.start+Number(t))
}
for(const key of ['axes','bridge','cap'])$(key).onclick=()=>{
 const s=action(arm()),tick=s.steps[positions[arm()]][0],times=special(s,key)
 if(times.length)move(times.find(t=>t>tick)??times[0])
}
$('compare').onchange=()=>{
 const k=$('compare').value
 keys[0]=k
 $('side').options[1].value=k
 $('side').options[1].textContent=k.toUpperCase()
 open(current,stroke()+1)
}
if(arg.get('compare')==='v168'){
 keys[0]='v168'
 $('compare').value='v168'
 $('side').options[1].value='v168'
 $('side').options[1].textContent='V168'
}
const first=data.films.brake
let index=cases.findIndex(c=>id(c)===arg.get('layout'))
if(index>=0)open(index,Number(arg.get('push')))
else open(cases.findIndex(c=>id(c)===id(first)),first.push,first.tick)
})()
