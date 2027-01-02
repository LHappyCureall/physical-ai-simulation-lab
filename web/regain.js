'use strict'
;(()=>{
const data=window.REGAIN176
const $=id=>document.getElementById(id)
const arg=new URLSearchParams(location.search)
const num=v=>Number.isFinite(v)?v.toFixed(2):'—'
const pretty=s=>s[0].toUpperCase()+s.slice(1)
const label=r=>pretty(r.split)+' '+String(r.case).padStart(3,'0')
const id=r=>r.split+'-'+r.case
const tbl=(name,headers,values)=>{
 $(''+name).innerHTML='<thead><tr>'+headers.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+
    values.map(row=>'<tr>'+row.map((v,i)=>i?'<td>'+v+'</td>':'<th scope="row">'+v+'</th>').join('')+'</tr>').join('')+'</tbody>'
}
if(!data){
 $('status').textContent='Verified study data could not be loaded. Open the published site or serve the complete web directory.'
 for(const e of document.querySelectorAll('section:not(#film),#films,#jump'))e.hidden=true
 return
}
const {paired,gate,ablate}=data.summary
const {cases,effects,runout,release}=data
const b=paired.full,base=paired.v172
const spin=data.rotation[3]
const pct=v=>num(100*v.successes/v.layouts)+'%'
const display=k=>k==='full'?'V176':k.toUpperCase()
const options=(a,fn)=>a.map((v,i)=>'<option value="'+i+'">'+fn(v,i)+'</option>').join('')
const yes=v=>v?'Yes':'No'
const trialLink=(r,push)=>'<a href="regain.html?layout='+id(r)+'&amp;push='+push+'#trials">'+label(r)+'</a>'
$('findings').innerHTML=[
 ['V176 joint success',pct(b),b.successes+'/'+b.layouts+' · V172 '+pct(base)],
 ['Planning P95',num(b.p95_ms)+' ms',b.calls+' decisions · V172 '+num(base.p95_ms)+' ms'],
 ['V175 four-step rotation',spin.n?num(spin.after)+'°':'No sequences',spin.n+' sequences · V171 '+num(spin.before)+'°']
].map(([title,value,detail])=>'<div><span>'+title+'</span><strong>'+value+'</strong><small>'+detail+'</small></div>').join('')
$('status').textContent='Planning includes arm checks and stop decisions. Rendering, pose estimation, visual feedback and execution are timed separately. Rotation compares both models on the same completed V176 sequences.'
const films=[...document.querySelectorAll('[data-film]')]
for(const k of ['gain','loss']){
 const r=data.films[k]
 if(r.selection==='paired_'+k)films.find(el=>el.dataset.film===k).textContent=k==='gain'?'Gained pass':'Lost pass'
}
function film(k){
 const r=data.films[k],movie=$('movie')
 for(const el of films)el.setAttribute('aria-pressed',el.dataset.film===k)
 movie.pause()
 movie.poster='v176-'+k+'.png'
 movie.src='v176-'+k+'.mp4'
 if(k==='studio'){
   $('caption').textContent=(r.source==='studio'?'Isaac Sim studio captures':'Overhead replay from measured poses')+' · First V176 run in each scene.'
 }else{
   const action=r.dispatched===false?'Decision ':'Push '
   const note=r.selection==='command_match'&&!r.added_match?'The issued path also matched an existing command. ':''
   $('caption').textContent=label(r)+' · '+action+r.push+' · '+r.title+' · '+note+'V176 finished '+num(r.full.final_mm)+' mm from goal with '+num(r.full.peak_mm)+' mm peak drift.'
 }
 $('jump').hidden=k==='studio'
 $('jump').onclick=()=>{
    if(k==='studio')return
    const index=cases.findIndex(c=>id(c)===id(r))
    if(index>=0){
      setReference('v172')
      open(index,r.dispatched===false?r.push-1:r.push,r.tick)
    }
 }
}
films.forEach(btn=>btn.onclick=()=>film(btn.dataset.film))
const initialFilm=films.some(btn=>btn.dataset.film===arg.get('film'))?arg.get('film'):'topup'
film(initialFilm)

const {topup,side}=effects
const offers=['topup','side']
const kindName={topup:'Follow-up',side:'Lateral'}
const bench=cases.flatMap((c,index)=>c.decisions.map(d=>({c,index,d})))
const menu=bench.filter(({d})=>d.braked||d.eligible||d.requested||d.topup.generated||d.side.generated)
const headline=(n,m)=>m===0?'No '+n+' command was issued.':m+' '+n+' command'+(m===1?' was':'s were')+' issued.'
$('outcome').textContent='Franka braked in '+effects.braked+' of '+cases.length+' layouts. At the next decision, fresh images confirmed '+effects.confirmed+' of '+effects.requested+' follow-up requests. '+headline('new follow-up',topup.executed)+' '+headline('new lateral',side.executed)
tbl('pipeline',['Candidate','Generated','Added','Issued'],offers.map(k=>[kindName[k],effects[k].generated,effects[k].screened,effects[k].executed]))
tbl('gap',['Exposure','Stops','Hold (mm)','Learned (mm)'],['onset','last'].map((k,i)=>{
 const m=runout[k].all
 return [i?'Last':'At brake',m.frames,num(m.stationary?.vector_mm),num(m.learned?.vector_mm)]
}))
$('support').textContent=runout.strokes?'Mean XY error across all stops, including those outside the model’s support. At the final exposure '+runout.last.supported.frames+' of '+runout.strokes+' estimates had enough recent observations and passed the height check.':'No speed cap activated in this evaluation.'
const palette={topup:'#ffb778',side:'#7cd4ff'}
function decisionChart(c,d){
 const before=c.full.actions[d.push-2],state=before.steps.at(-1)[1],goal=c.full.goal
 const lines=d.offers.concat(d.issued?[{xy:d.issued,source:'issued'}]:[])
 const all=lines.flatMap(a=>[a.xy.slice(0,2),a.xy.slice(2,4)]).concat(state.map(p=>p.slice(0,2)),[goal])
 const [xs,ys]=[0,1].map(k=>all.map(p=>p[k]))
 const mid=v=>(Math.min(...v)+Math.max(...v))/2
 const range=v=>Math.max(...v)-Math.min(...v)
 const scale=Math.min(446/(range(xs)+36),214/(range(ys)+36))
 const map=p=>[250+(p[0]-mid(xs))*scale,168-(p[1]-mid(ys))*scale]
 const circle=(p,r,color,fill='none')=>'<circle cx="'+map(p)[0]+'" cy="'+map(p)[1]+'" r="'+r+'" stroke="'+color+'" fill="'+fill+'" stroke-width="2"/>'
 let art=text(16,26,label(c)+'    /    Decision '+d.push)
 for(let j=0;j<state.length;j++){
   const color=j?'#709bea':'#ff9d5c'
   art+=circle(state[j],8,color,color)
 }
 art+=circle(goal,10*scale,'#6cfac3')+circle(goal,2,'#6cfac3','#6cfac3')
 for(const p of lines){
   const [x,y]=map(p.xy),[u,v]=map(p.xy.slice(2)),chosen=p.source==='issued'
   const code=chosen?'#fff':palette[p.source]
   const w=chosen?2.6:p.matched?8:2
   art+='<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+code+'" stroke-width="'+w+'" stroke-dasharray="'+(chosen||p.inserted?'none':'5 4')+'"/>'
   art+=circle(p.xy.slice(2),3.3,code,code)
 }
 for(const [i,k] of ['topup','side','issued'].entries()){
   const x=[16,192,355][i],color=palette[k]||'#fff'
   art+=seg(x,321,x+24,321,color)+text(x+30,326,kindName[k]||'Issued')
 }
 svgFrame($('offers'),500,344,art)
}
function decision(i){
 const {c,d}=menu[i]
 const prev=c.full.actions[d.push-2]
 const hint=Object.values(prev.risk?.runout||{}).at(-1)
 $('decision').value=i
 $('decisionTitle').textContent=label(c)+' · Decision '+d.push
 const notes=[]
 if(hint)notes.push('The brake forecast left '+num(hint.gap_mm)+' mm to goal. '+(!hint.supported?'The estimate was outside the supported range.':!d.requested?'No follow-up was requested.':d.confirmed?'The next image confirmed the request.':'The request did not pass confirmation.'))
 if(d.eligible)notes.push('The position met the lateral search criteria.')
 const matches=offers.filter(k=>d[k].executed)
 notes.push(!d.issued?'No push was issued.':matches.length?'The arm used a new '+matches.map(k=>kindName[k].toLowerCase()).join(' and ')+' command.':'The arm used an existing command.')
 $('decisionInfo').textContent=notes.join(' ')
 tbl('offersTable',['Source','Offered','Added','Issued'],offers.map(k=>[kindName[k],d[k].generated,d[k].screened,yes(d[k].executed)]))
 decisionChart(c,d)
}
$('decisionPanel').hidden=!menu.length
if(menu.length){
 $('decision').innerHTML=options(menu,({c,d})=>label(c)+' · '+d.push+(d.topup.executed?' · follow-up':d.side.executed?' · lateral':d.braked?' · after brake':' · lateral search'))
 $('decision').onchange=()=>decision(+$('decision').value)
 $('nextDecision').onclick=()=>decision((+$('decision').value+1)%menu.length)
 $('viewDecision').onclick=()=>{
    const {index,d}=menu[+$('decision').value]
    open(index,d.issued?d.push:d.push-1)
    $('trials').scrollIntoView()
 }
}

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
if(menu.length){
 const start=menu.findIndex(({c,d})=>id(c)===arg.get('layout')&&d.push===Number(arg.get('push')))
 const issued=menu.findIndex(({d})=>d.topup.executed||d.side.executed)
 decision(start>=0?start:Math.max(0,issued))
}
function chart(){
 if(!forks.length)return
 const row=forks[+$('fork').value],metric=$('metric').value,lines=row.streams
 const limit=metric==='err'?10:20,n=+$('cursor').max,t=+$('cursor').value
 const top=4*Math.ceil(Math.max(limit*1.2,...lines.flatMap(l=>l[metric]))/4)
 const w=Math.max(250,$('plot').parentElement.clientWidth-46),h=246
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
 if(!forks.length)return
 $('fork').value=i
 const row=forks[i],arms=row.streams
 $('other').disabled=repeatOf(row)<0
 $('cursor').max=Math.max(...arms.map(l=>l.t.at(-1)))
 $('cursor').value=$('cursor').max
 tbl('choices',['Push '+row.push,'Goal mm','Peak mm','Return','Result'],arms.map((s,j)=>[names[j],num(s.final_mm),num(s.peak_mm),s.return_value.toFixed(3),s.success?'Pass':'Miss']))
 tbl('stepValues',['Contact','Push','Along mm','Side mm','Peak mm'],arms.flatMap((r,j)=>r.steps.map(q=>[names[j],q.push,num(q.along_mm),num(q.side_mm),num(q.peak_mm)])))
 tbl('components',['Contact','First','Later','Terminal'],arms.map((r,j)=>[names[j],...r.parts.map(v=>v.toFixed(3))]))
 $('actor').textContent='On this '+({train:'training',holdout:'held-out',calibration:'calibration'}[row.stage])+' pair, the V176 two-action rule picks the '+names[row.pick].toLowerCase()+' command. The predicted return difference is '+row.gain.toFixed(3)+' with bootstrap SD '+row.sd.toFixed(3)+' and a margin of '+row.margin.toFixed(3)+'. The commands differ by '+num(row.distance)+' mm across their four start and end coordinates. Online MPC also checks geometry and contact risk.'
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
const stages=Object.entries(effects.by_push)
const total=k=>stages.reduce((n,[,r])=>n+r[k],0)
$('pathCount').textContent='Across all post-probe decisions, '+total('credited')+' candidates earned credit. '+(total('reranked')?'The return term changed the leading choice '+total('reranked')+' times, with '+total('survived')+' changes retained after approach checks.':'The return term never changed the leading choice.')+' '+(audit.survived?'Third-push repeats found '+audit.stable_wins+' starts with two gains and '+audit.ever_lost+' with at least one loss.':'No third-push change reached the arm, so there is no physical comparison to replay here.')
tbl('stages',['Push','Evidence','Credit','Rotation Δ','Return Δ','Kept'],stages.map(([k,r])=>[k,k==='3'?'Paired':'Observed',r.credited,r.edge_changed,r.reranked,r.survived]))
const training=data.training
const observed=['2','4','5'].map(k=>'push '+k+' '+(training[k].enabled?'round '+training[k].retained:'disabled')).join(' · ')
const hold=training['3'].holdout
$('learning').textContent='Continuation models after calibration · '+observed+'. In '+hold.executions+' held-out third-push executions, the two-action rule switched '+hold.switches+' times. It passed '+hold.selected+' compared with '+hold.baseline+' for the nominal policy.'
tbl('riskReport',['Group','Starts','Expected','Observed','Restricted'],[['All',risk.all],['High estimate',risk.high],...Object.entries(risk.by_family)].map(([name,row])=>[pretty(name),row.n,num(row.expected),row.observed,row.restricted]))
tbl('competition',['Rule for target candidates','Count'],Object.entries(pairedImpact.reasons).map(([k,v])=>[pretty(k),v]))
const picked=pairedImpact.rows
$('actual').hidden=!picked.length
const repeats=picked.filter(r=>r.repeat===0)
tbl('repeatTest',['Layout','Policy','Passes','Breaches'],repeats.flatMap(r=>{
 const all=picked.filter(x=>id(x)===id(r))
 return ['norl','full'].map(m=>[label(r),m==='full'?'Learned':'V148 term',
 all.filter(x=>x[m].success).length+'/'+all.length,all.filter(x=>x[m].breach).length])
}))
$('rerank').innerHTML=options(picked,r=>label(r)+' · Run '+(1+r.repeat)+' · '+(r.full.success===r.norl.success?'Same result':r.full.success?'Gained':'Lost'))
function trace(j){
 if(!picked.length)return
 $('rerank').value=j
 const r=picked[j],items=[r.full,r.norl],c=['#65e8dc','#ffac79'],goal=r.full.goal
 const all=items.flatMap(a=>a.xy).concat([[goal[0]-12,goal[1]-12],[goal[0]+12,goal[1]+12]])
 const [X,Y]=[0,1].map(k=>all.map(p=>p[k]))
 const lo=Math.min(...X),hi=Math.max(...X),bottom=Math.min(...Y),top=Math.max(...Y)
 const w=Math.max(250,$('paths').parentElement.clientWidth-48),h=300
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
 tbl('pathsTable',['Policy','Goal mm','Peak mm','Result'],items.map((a,i)=>[i?'V148 term':'Learned',num(a.final_mm),num(a.peak_mm),a.success?'Pass':'Miss']))
 $('observed').textContent=r.changed?'Both proposals reached the robot. The recorded third commands differed.':'The two proposals did not lead to distinct confirmed commands. No distinct action effect can be assigned to this pair.'
}
$('rerank').onchange=()=>trace(+$('rerank').value)
$('advance').onclick=()=>trace((+$('rerank').value+1)%picked.length)
window.addEventListener('resize',()=>trace(+$('rerank').value))
trace(Math.max(0,picked.findIndex(r=>r.changed&&r.full.success!==r.norl.success)))
const matched=picked.findIndex(r=>id(r)===arg.get('replay'))
if(matched>=0)trace(matched)

const adaptive=data.adaptive
const sequence=adaptive.rows||[]
const deg=v=>Number.isFinite(v)?num(v)+'°':'—'
const interval=spin.after_ci95?.map(deg).join(' to ')||'unavailable'
$('spinNote').textContent=spin.n?'Across '+spin.n+' complete four-command sequences, V175 finished below 10° in '+spin.below_10_deg+' cases. The 95% interval for the mean spans '+interval+'. '+(release.checks.rotation?'The upper bound meets the stability criterion.':'Stable sub-10° accuracy requires at least 30 sequences and an upper bound below 10°.'): 'No four-command sequence completed. The stability check remains open.'
tbl('spin',['Steps','Windows','V171','V175','P95'],data.rotation.map((r,i)=>[i+1,r.n,deg(r.before),deg(r.after),deg(r.p95_after)]))
tbl('removed',['Steps','Stepwise','Endpoint','Extreme'],data.components.map((r,i)=>[i+1,...['increment_update','endpoint_update','extreme_update'].map(k=>deg(r[k]?.first))]))
const meanDeg=k=>deg(sequence.reduce((n,r)=>n+r[k],0)/sequence.length)
$('refresh').textContent=sequence.length?'In a separate offline test, the event trigger restarted '+adaptive.restarts+' of '+sequence.length+' forecasts from a later image. Across the same complete sequences the mean endpoint error was '+meanDeg('adaptive_deg')+' with this rule and '+meanDeg('matched_random_mean_deg')+' with random restarts matched by scene and timing.':'No complete sequence was available for the visual restart test.'
const extremes=sequence.filter(r=>r.open_deg>30).sort((a,b)=>b.open_deg-a.open_deg)
$('extremes').hidden=!extremes.length
tbl('extremeRows',['Layout','Open loop','Restart after','With rule'],extremes.map(r=>[
 trialLink(r,r.restart_after||2),deg(r.open_deg),r.restart_after?'Push '+r.restart_after:'—',deg(r.adaptive_deg)]))

const diff=paired.changes.v172
$('gain').textContent='V176 and V172 passed together in '+diff.both+' layouts. V176 gained '+diff.gained+' '+(diff.gained===1?'pass':'passes')+' and lost '+diff.lost+'. Both missed '+diff.neither+'. The paired 95% bootstrap interval for the change spans '+paired.previous_ci_pp.map(num).join(' to ')+' percentage points.'
tbl('pairs',['Scene','V148','V172','V176'],[...Object.entries(paired.families),['overall',paired]].map(([name,r])=>[pretty(name),...['v148','v172','full'].map(k=>r[k].successes+'/'+r[k].layouts)]))
tbl('changes',['V176 vs','Gained','Lost','Drift + / −','Exact p'],['v148','v172'].map(k=>{
 const d=data.comparisons[k]
 return [display(k),d.wins,d.losses,d.extra_breaches+' / '+d.avoided_breaches,d.exact_p.toFixed(3)]
}))
$('latencies').textContent='Drift + / − counts new and avoided violations. The exact two-sided paired test uses only discordant pass outcomes. Against V148 the 95% interval spans '+paired.gain_ci_pp.map(num).join(' to ')+' points. Planning P95 for V176 in ms · '+Object.entries(paired.families).map(([k,v])=>pretty(k)+' '+num(v.full.p95_ms)).join(' · ')
const controls={full:'Full V176',twin:'Full repeat',v172:'V172',norepeat:'Single-run training',norunout:'No follow-up proposals',norl:'V148 return term',noside:'No lateral model',nospin:'V171 rotation'}
tbl('controls',['Variant','Passes','Breaches','P95 (ms)'],Object.entries(controls).map(([k,title])=>[title,ablate[k].successes+'/'+ablate[k].layouts,ablate[k].breaches,num(ablate[k].p95_ms)]))
const twin=ablate.repeat
$('twin').textContent='Two full runs used fresh RGB-D images on each layout. They matched on '+twin.commands+' command histories, '+twin.physical+' physical trajectories and '+twin.success+' pass outcomes. These small samples are diagnostic.'
$('gate').textContent='Qualification on '+gate.full.layouts+' separate layouts yielded '+gate.v148.successes+' passes for V148 and '+gate.full.successes+' for V176. '+display(release.default)+' is the release default.'
const checkNames={qualification:'Qualification passes',qualification_drift:'Qualification drift',qualification_latency:'Qualification latency',exact_pairs:'Matched branch histories',closed_loop_repeat:'Repeated physical trajectories',retention:'Historical retention',improved_actions:'Repeatable action improvements',joint:'At least 82 passes and more than V148',paired_gain:'Positive lower bound against V148',drift:'No extra violations vs V148',latency:'Planning P95 below 80 ms',rotation:'Stable four-step rotation',previous:'Improvement and safety vs V172'}
tbl('checks',['Requirement','Result'],Object.entries(release.checks).map(([k,v])=>[checkNames[k]||k,v?'Met':'Unmet']))

const rankName=m=>m==='full'?'V176':'V148'
const checks=data.routes
const metric=(n,t)=>'<div><b>'+n+'</b>'+t+'</div>'
$('routeStats').innerHTML=metric(b.successes+'/108','V176 on every layout')+metric(checks.paired.metrics.successes+'/108','Selected before the pair')+metric(checks.deploy.metrics.successes+'/12','Single-controller check')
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
 $('reason').textContent=pretty(scene)+' started on '+rankName(r.start)+'. V148 passed '+rule.baseline.passes+'/6 and V176 passed '+rule.candidate.passes+'/6 with P95 '+num(rule.candidate.p95_ms)+' ms. '+(why.length?'V176 '+why.join(' and ')+'.':'V176 qualified for a provisional trial.')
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
 $('revoke').textContent=explain('Selected pairs',r)+' '+explain('Single-controller trials',single)+' Released controller for this scene · '+display(data.release.scenes[scene])+'.'
}
document.querySelectorAll('[data-scene]').forEach(b=>b.onclick=()=>route(b.dataset.scene))
route(sceneList.includes(arg.get('scene'))?arg.get('scene'):'high')
const keys=['v172','full']
const pair=c=>c.full.passed?(c[keys[0]].passed?'both':'gained'):(c[keys[0]].passed?'lost':'neither')
const types={all:'All',both:'Both passed',gained:'Gained',lost:'Lost',neither:'Both missed'}
let current=0,filter='all',positions={v148:0,v172:0,full:0}
$('trial').innerHTML=options(cases,label)
function allowed(i){return filter==='all'||filter===pair(cases[i])}
function highlight(){
 if(!allowed(current))filter='all'
 for(const el of $('filters').children)el.setAttribute('aria-pressed',filter===el.dataset.filter)
 document.querySelectorAll('[data-pair]').forEach((e,i)=>{
    e.setAttribute('aria-pressed',i===current)
    e.disabled=!allowed(i)
    $('trial').options[i].disabled=e.disabled
 })
}
function setReference(key){
 keys[0]=key
 filter='all'
 $('compare').value=key
 $('side').options[1].value=key
 $('side').options[1].textContent=display(key)
 $('filters').innerHTML=Object.entries(types).map(([key,name])=>'<button data-filter="'+key+'">'+(key!=='all'?'<i class="'+key+'"></i>':'')+name+' · '+cases.filter(r=>key==='all'||pair(r)===key).length+'</button>').join('')
 $('grid').innerHTML=cases.map((r,i)=>(r.case===0?'<b>'+pretty(r.split)+'</b>':'')+'<button data-pair="'+i+'" aria-label="'+label(r)+' · '+types[pair(r)]+'" class="'+pair(r)+'">'+String(r.case).padStart(2,'0')+'</button>').join('')
 for(const e of $('filters').children){
   e.disabled=!cases.some(r=>e.dataset.filter==='all'||e.dataset.filter===pair(r))
   e.onclick=()=>{filter=e.dataset.filter;open(cases.findIndex((_,i)=>allowed(i)))}
 }
 document.querySelectorAll('[data-pair]').forEach((button,i)=>button.onclick=()=>open(i))
}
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
   const t=p[0]-s.start
   if(r.extra.includes(t))summary+='<br><strong>Additional RGB-D exposure</strong>'
   const stop=r.brake[t]
   if(stop)summary+='<br>Neighbor '+stop[2]+' projected drift '+num(stop[3])+' mm'+(stop[1]?' · forward speed cap active':'')
   const hint=r.runout[t]
   if(hint)summary+='<br><strong>Brake forecast '+num(hint.gap_mm)+' mm to goal</strong> · '+(hint.request?'requested travel '+num(hint.amount_mm)+' mm':hint.supported?'no follow-up requested':'outside supported range')
   const d=cases[current].decisions[stroke()-1]
   const source=d.topup.executed?'New follow-up command':d.side.executed?'New lateral command':'Existing command'
   summary+='<br><span class="em">'+source+'</span> · '+d.topup.generated+' follow-up and '+d.side.generated+' lateral proposals'
   if(r.side_mm)summary+='<br>Predicted remaining gap · along '+num(r.side_mm[0])+' mm · side '+num(r.side_mm[1])+' mm'
   summary+='<br>Plan horizon '+r.steps+' · rotation cost '+num(r.rotation_mm)+' mm · adaptive risk cost '+num(r.fee)+' mm'
   if(r.decision!=='outside'){
     const contact=r.contact===null?'n/a':num(100*r.contact)+'%'
     summary+='<br>Return model · '+r.model+' · '+r.decision+' · contact risk '+contact
     if(r.decision!=='singleton'&&r.decision!=='other body'){
        summary+='<br>Predicted return change '+r.advantage.toFixed(3)+' · required margin '+r.margin.toFixed(3)+' · gain adjustment '+r.branch.toFixed(3)
     }
   }
   summary+='<br>Event score '+num(r.score*100)+'% · refresh threshold '+num(r.threshold*100)+'% · extra frames '+r.extra.length
 }
 $('readout').innerHTML=summary
 $('cap').disabled=!brakes(s).length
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
function brakes(s){
 return Object.entries(s.risk?.brake||{}).filter(([,v])=>v[1]).map(([t])=>s.start+Number(t))
}
$('cap').onclick=()=>{
 const s=action(arm()),tick=s.steps[positions[arm()]][0],times=brakes(s)
 if(times.length)move(times.find(t=>t>tick)??times[0])
}
$('compare').onchange=()=>{
 setReference($('compare').value)
 open(current,stroke()+1)
}
setReference(arg.get('compare')==='v148'?'v148':'v172')
const first=initialFilm==='studio'?data.films.topup:data.films[initialFilm]
const index=cases.findIndex(c=>id(c)===arg.get('layout'))
if(index>=0)open(index,Number(arg.get('push')))
else open(cases.findIndex(c=>id(c)===id(first)),first.dispatched===false?first.push-1:first.push,first.tick)
})()
