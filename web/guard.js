'use strict'

function startGuard(study) {
  const $=id=>document.getElementById(id)
  const {layouts,primary,controls,films,gate,spin}=study
  const title=r=>r.split[0].toUpperCase()+r.split.slice(1)+' '+String(r.case).padStart(3,'0')
  const result=r=>Number(r.arms[0].ok)+2*Number(r.arms[1].ok)
  const labels=['Neither','V120 only','V124 only','Both']
  const colors=['#d4ddeb','#d15336','#2549e5','#06745e']
  const digits=v=>v.toFixed([10,20].some(t=>Math.abs(v-t)<.005)?5:2)
  const mm=v=>digits(v)+' mm'
  const ms=v=>v.toFixed(2)+' ms'
  const pct=v=>(100*v).toFixed(1)+'%'
  const $text=(id,txt)=>{$(id).textContent=txt}
  function cells(id,list){
    const row=$(id).insertRow()
    for(const item of list) row.insertCell().textContent=item
    return row.cells
  }
  const names={full:'V124',v46:'V46',v120:'V120',noearly:'No early',nopair:'No actor',nospin:'V119 spin',fixed:'Fixed'}
  for(const [name,data] of [['primary',primary],['controls',controls]]) {
    for(const [tag,row] of Object.entries(data))
      cells(name,[names[tag],row.wins,row.breaches,ms(row.ms)])
  }
  const totals=labels.map((_,i)=>layouts.filter(r=>result(r)===i).length)
  $text('compare','V124 passed '+primary.full.wins+' of '+layouts.length+' layouts ('+pct(primary.full.wins/layouts.length)+').')
  const points=p=>(p>0?'+':'')+(p*100).toFixed(2)
  $text('delta','V124 alone passed '+totals[2]+' trials. V120 alone passed '+totals[1]+'. The rate changed by '+points(study.paired.improvement)+
    ' percentage points. The paired bootstrap 95% interval spans '+study.paired.ci95.map(points).join(' to ')+'. The exact paired test gave p = '+study.exact.toFixed(3)+'.')
  for(const [name,x] of Object.entries(study.funnel)){
    cells('funnel',[name[0].toUpperCase()+name.slice(1),...['reached','issued','queued','continued','passed'].map(k=>x[k])])
  }
  const f=study.funnel.all
  $text('effect','Franka reached '+f.reached+' fourth-push searches and selected a two-command plan '+f.queued+' times. Select a layout to compare the two controllers after each push.')
  $text('reachSummary','The controller executes one verified action at a time. A longer queue is a forecast of possible future contacts.')
  const plans=layouts.filter(r=>r.search[4]?.queued)
  const counts=labels.map((_,i)=>plans.filter(r=>result(r)===i).length)
  $text('pairedSubset','Of the '+plans.length+' layouts where V124 selected two pushes, both controllers passed '+counts[3]+', V124 alone passed '+counts[2]+', V120 alone passed '+counts[1]+' and both failed '+counts[0]+'. The controller chose when to plan two pushes, so this subset cannot establish the effect of planning ahead.')
  const branches=study.restarts
  for(const [i,x] of branches.entries())$('branch').add(new Option(title({...x,case:x.source}),i))
  function showBranch(){
    const x=branches[$('branch').selectedIndex]
    $('branchRows').replaceChildren()
    for(const [arm,label] of [['stay','Original'],['swap','Alternative']]){
      const a=x[arm]
      cells('branchRows',[x.push,label,digits(a.miss_mm),digits(a.peak_mm),a.success?'Yes':'No',a.strokes])
    }
    const delta=x.returns.swap[2]-x.returns.stay[2]
    $text('branchNote','At push '+x.push+', the change in discounted return was '+(delta>=0?'+':'')+delta.toFixed(3)+'. The two replay starts and the archived state differed by at most '+x.translation_mm.toFixed(5)+' mm and '+x.rotation_deg.toFixed(5)+'°.')
  }
  $('branch').onchange=showBranch
  $('nextBranch').onclick=()=>{$('branch').selectedIndex=($('branch').selectedIndex+1)%branches.length;showBranch()}
  const separated=branches.filter(x=>Math.abs(x.returns.swap[2]-x.returns.stay[2])>.10).length
  $text('sampleNote',separated+' of '+branches.length+' training pairs had a return difference above 0.10 in absolute value. Each restart uses the recorded object poses and velocities, with Franka parked and fresh physics contact caches. Peak drift includes motion before the restart.')
  showBranch()
  const qualification=gate.qualification
  $text('decision',names[gate.default]+(gate.default==='v46'?' remains the default.':' earned promotion.')+' On 12 qualification layouts V120 passed '+qualification.v120.successes+' and V124 passed '+qualification.full.successes+'. Independent promotion requires at least 82 passes, more than V120, no additional drift breaches and planning P95 below 80 ms.')
  const checks={qualification:'Qualification wins',qualification_drift:'Qualification drift',
    qualification_latency:'Qualification P95',retention:'Training retention',joint:'Independent wins',
    drift:'Independent drift',latency:'Independent P95',rotation:'Stable rotation'}
  for (const [key,ok] of Object.entries(gate.checks)){
    const row=cells('rules',[checks[key],ok?'Pass':'Hold'])
    row[1].className=ok?'met96':'fail96'
  }

  const ci=gate.rotation.pooled_ci95
  $text('rotation',ci?'Across '+spin.windows+' complete V124 sequences the four-step error averaged '+spin.rotation_deg.before.toFixed(2)+'° for V119 and '+spin.rotation_deg.after.toFixed(2)+'° for V123 (95% interval '+ci.map(x=>x.toFixed(2)+'°').join(' to ')+'). Promotion needs at least 30 windows and an upper bound below 10°.':'No complete windows.')
  $text('refreshNote','Each column compares the same '+spin.windows+' final orientations. Changing the start also changes how many actions remain.')
  const lift=study.release.full
  $text('releaseSummary','During lift the V124 camera supplied '+lift.release_frames+' frames. Both neighbors were visible on '+lift.release_both_visible+' frames. The controller changed the requested offset '+lift.release_changed+' times across '+lift.release_changed_actions+' actions. A changed request alone cannot establish whether a breach was prevented.')
  const base='https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/reference/guard/paired/'
  const current=()=>layouts[$('trial').selectedIndex]
  const push=()=>Number($('stroke').value)
  const stamp=(r,k)=>title(r)+' · '+(k?'Push '+k:'Reset')
  const detail=(r,k)=>r.arms[1].timeline[k-1]
  function explain(r,k){
    const q=r.search[k],a=detail(r,k),info=q?.reach
    $('predictions').replaceChildren()
    const marker=stamp(r,k)+' · '
    const note=!k?'Both arms start at the same assigned poses.':k===1?'Both controllers probe before estimating physical properties.':
      !q?'The arm finished or stopped before this search.':!a?'No verified command was issued.':
      q.retry?'The original search failed. Franka used a short retry.':
      q.selected?'The solver selected one of the new approach directions or travel lengths.':
      q.active?'The solver kept a conventional action after reviewing extra options.':
      a.body?'Franka moved a neighbor.':'Franka pushed the target.'
    const tipped=a&&Math.max(...a.tilt_deg)>=45?' A neighbor tilted by 45° or more. See the lift panel below.':''
    $text('explain',marker+note+tipped+' '+(q?'The first search retained '+q.retained+' candidates and verified '+q.count+' queues.':''))
    let summary='Select push four or five to inspect the terminal model. The estimates use only completed movements and a physics forecast.'
    const joint=q?.terminal.joint,t=q?.finish
    $('queueBox').hidden=!(joint&&q.queued)
    if(!$('queueBox').hidden)drawQueue(q)
    $text('queueNote',joint?'The solver verified '+q.queues+' feasible two-push '+(q.queues===1?'plan. ':'plans. ')+(q.queued?'Franka chose a pair.':a?'Franka chose a single push.':'Franka stopped.'):'')
    if(t?.success!=null){
      for(const [key,v] of [['Joint pass',pct(t.success)],['Return',t.return_value.toFixed(3)],['Final excess',mm(t.miss_mm)],['Tilt score',t.tip.toFixed(2)]]){
        const box=document.createElement('div'),dt=document.createElement('dt'),dd=document.createElement('dd')
        dt.textContent=key;dd.textContent=v;box.append(dt,dd);$('predictions').append(box)
      }
      summary=marker+'The selected contact had a return adjustment of '+mm(t.return_m*1000)+' and a tilt penalty of '+mm(t.tip_m*1000)+'. Lower cost is preferred. The tilt score is a severity index.'
    }else if(info){
      const values=[['Joint pass',pct(info.success)],['Expected progress',mm(info.progress_mm)],['Final excess',mm(info.shortfall_mm)],['Risk of falling behind',pct(info.urgency)]]
      for(const [key,value] of values){
        const box=document.createElement('div'),dt=document.createElement('dt'),dd=document.createElement('dd')
        dt.textContent=key;dd.textContent=value;box.append(dt,dd);$('predictions').append(box)
      }
      summary=marker+(q.active?'The planner added '+q.offered+' options. The GPU retained '+q.kept+' and '+q.allowed+' verified queues started with one of them.':'The usual search was sufficient under the trigger rule.')+' Search expands at 40% risk or 6 mm expected final excess over the goal tolerance.'
    }
    $text('reachText',summary)
    const progress=a?a.before_mm-a.after_mm:0
    $text('actual',a?'Target error went from '+mm(a.before_mm)+' to '+mm(a.after_mm)+'. '+(progress>=0?mm(progress)+' closer.':mm(-progress)+' farther away.')+(info?' The equal share for this push was '+mm(Math.max(0,a.before_mm-10)/(6-k))+'.':''):'')
  }

  function label(x,y,value,anchor='middle'){
    return '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+value+'</text>'
  }
  function line(x1,y1,x2,y2,stroke,dash=''){
    return '<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+stroke+'" stroke-dasharray="'+dash+'"/>'
  }
  function curve(pts,color,width=2.6){
    return '<polyline points="'+pts.map(p=>p.join(',')).join(' ')+'" stroke="'+color+'" stroke-width="'+width+'" stroke-linejoin="round" fill="none"/>'
  }
  function drawQueue(q){
    const a=q.queued,b=q.issued
    paths('replan',a,b,'Planned')
    const gap=j=>mm(1000*Math.hypot(a[j]-b[j],a[j+1]-b[j+1]))
    $text('planChange','The queue predicted a final error of '+mm(q.planned_mm)+'. '+(b?'After the next image, the fifth command shifted the starting point by '+gap(0)+' and the endpoint by '+gap(2)+'.':'The controller issued no fifth command.'))
  }
  function paths(id,a,b,alt){
    const both=b?[a,b]:[a]
    const xs=both.flatMap(c=>[c[0],c[2]]),ys=both.flatMap(c=>[c[1],c[3]])
    const mid=v=>(Math.max(...v)+Math.min(...v))*.5
    const s=Math.min(330/Math.max(.03,Math.max(...xs)-Math.min(...xs)),105/Math.max(.03,Math.max(...ys)-Math.min(...ys)))
    const x=v=>200+(v-mid(xs))*s,y=v=>108-(v-mid(ys))*s
    let plot=label(12,24,alt,'start')+line(102,20,149,20,'#a9d6ff','6 3')+label(188,24,b?'Executed':'Stopped','start')
    if(b)plot+=line(266,20,320,20,'#5ce2b5')
    for(const [i,c] of both.entries()){
      const dx=x(c[2]),dy=y(c[3]),r=Math.atan2(dy-y(c[1]),dx-x(c[0])),color=i?'#5ce2b5':'#a9d6ff'
      const points=[r-.45,r+.45].map(v=>[dx-12*Math.cos(v),dy-12*Math.sin(v)])
      plot+=line(x(c[0]),y(c[1]),dx,dy,color,i?'':'6 4').replace('<line','<line stroke-width="'+(i?2.6:4)+'"')
      plot+=curve([points[0],[dx,dy],points[1]],color)
    }
    $(id).innerHTML=plot
  }
  let rule='without'
  const switches=[...document.querySelectorAll('[data-rule]')]
  for(const el of switches)el.onclick=()=>{rule=el.dataset.rule;showSafety(current(),push())}
  function showSafety(r,k){
    const q=r.search[k],a=q?.guard
    $('effectBox').hidden=!a
    $('riskRows').replaceChildren()
    if(!a){
      $text('earlyNote',stamp(r,k)+' · Select the second or third push, or jump to an alarm.')
      return
    }
    for(const b of switches)b.setAttribute('aria-pressed',String(b.dataset.rule===rule))
    const step=detail(r,k),alt=a[rule]
    $text('earlyNote',stamp(r,k)+' · '+(a.alarm?'The early guard was active. ':'No early alarm. ')+
      'The controller requested '+step.hz+' Hz RGB-D.'+(a.faster?' This alarm raised the rate from 15 Hz.':''))
    const issued=q.first,other=alt.command
    paths('effectPlot',other,issued,'Alternative')
    for(const row of [['Estimated breach risk',pct(a.breach)],['Estimated peak drift',mm(a.peak_mm)],
      ['Measured peak this push',mm(step.peak_mm)],['Expected return',a.return_value.toFixed(3)],
      ['Early cost adjustment',mm(a.fee_m*1000)]])cells('riskRows',row)
    const dist=i=>mm(1000*Math.hypot(other[i]-issued[i],other[i+1]-issued[i+1]))
    $text('effectNote',alt.changed?'On the same feasible set, the selected tool path changed by '+dist(0)+' at the start and '+dist(2)+' at the end. The dashed alternative was never executed in this trial.':'Both rankings chose the same first contact. The two arrows overlap.')
  }
  const event=study.tip,tipClock=$('tipClock')
  const phases=['Approach','Descent','Push','Lift','Park','Settle']
  const pushBegin=event.phase.indexOf(2)
  const part=t=>t===pushBegin?'Start of push':phases[event.phase[Math.max(0,t-1)]]
  tipClock.max=event.phase.length
  const tiltName=event.body===1?'red':'green'
  const tipForecast=layouts[films.tip].timing[event.push]
  $text('forecastTip','The V123 reconstruction from the original planning inputs predicted '+tipForecast.tilt[event.body].toFixed(2)+'° peak inclination and a '+pct(tipForecast.tilt_prob[event.body][2])+' risk of reaching 45°. The measured peak was '+Math.max(...event.angle).toFixed(2)+'°. The controller retained the V120 tilt cost. One event cannot establish how well the new forecast generalizes.')
  $text('tipDesc',event.name+' · Push '+event.push+'. The '+tiltName+' neighbor tilted past 45° during '+part(event.first).toLowerCase()+', '+Math.round((pushBegin-event.first)*1000/240)+' ms before the horizontal push began. The planner estimated a drift bound of '+mm(event.limit)+'. Measured drift reached '+mm(Math.max(...event.drift))+'.'+(event.missing?' The camera lost this pose after the push.':''))
  function inspectTip(t){
    tipClock.value=t
    $('tipValue').value=(event.start+t)+' · '+part(t)+' · '+event.angle[t].toFixed(2)+'° · '+mm(event.drift[t])
    for(const [id,data,units,limit] of [['tiltTrace',event.angle,'Inclination · degrees',45],['driftTrace',event.drift,'Drift · mm',20]]){
      const x=i=>38+415*i/event.phase.length
      const top=Math.ceil(Math.max(...data,limit)/10)*10,y=v=>172-134*v/top
      const start=x(event.phase.indexOf(1)),stop=x(event.phase.indexOf(2))
      let content='<rect x="'+start+'" width="'+(stop-start)+'" y="30" height="145" fill="#344959"/>'
      content+=label(38,20,units,'start')
      for(const v of [0,limit,top]){
        content+=line(38,y(v),453,y(v),v===limit?'#ffce63':'#486073',v===limit?'5 4':'')
        content+=label(33,y(v)+3,v,'end')
      }
      content+=curve(data.map((a,i)=>[x(i),y(a)]),'#ff9a84')
      content+=line(x(t),30,x(t),177,'white')+label(38,196,'0 s','start')+label(453,196,(event.phase.length/240).toFixed(2)+' s','end')
      $(id).innerHTML=content
    }
  }
  tipClock.oninput=()=>inspectTip(Number(tipClock.value))
  $('firstBreach').onclick=()=>inspectTip(event.crossed)
  $('firstBreach').disabled=event.crossed==null
  $('firstTip').onclick=()=>inspectTip(event.first)
  $('pushBegin').onclick=()=>inspectTip(pushBegin)
  $('tipEnd').onclick=()=>inspectTip(event.phase.length)
  inspectTip(event.first)
  function drawTime(){
    const r=current(),k=push(),cursor=Number($('clock').value)
    const moves=r.arms.map(a=>a.timeline[k-1])
    const start=Number($('clock').min),end=Number($('clock').max)
    const x=t=>44+418*(t-start)/(end-start)
    const cap=Math.max(25,...moves.map(a=>a?5*Math.ceil((a.peak_mm+1)/5):0))
    const y=v=>194-154*v/cap
    const pretty=t=>Math.round(t*1000/240)+' ms'
    $('time').value=pretty(cursor)
    for(const [j,a] of moves.entries()){
      const svg=$('wave'+j)
      $text('phase'+j,stamp(r,k))
      if(!a){
        svg.innerHTML=label(240,123,'No stroke at this step')
        $text('read'+j,'Select an earlier push.')
        continue
      }
      let plot='<rect x="'+x(0)+'" y="30" width="'+(x(a.end)-x(0))+'" height="174" fill="#22425b"/>'
      plot+=label(44,21,'Push · mm','start')+label(x(a.end/2),21,'Lift')
      for(const d of [0,10,20,cap]){
        plot+=line(44,y(d),462,y(d),d===20?'#ffce63':'#36516c',d===20?'6 4':'')
        plot+=label(36,y(d)+4,d,'end')
      }
      for(const t of [start,0,end])plot+=label(x(t),232,pretty(t),t===start?'start':t===end?'end':'middle')
      const tick=cursor-a.start
      for(const [n,color] of ['#ff876c','#5de5b3'].entries()){
        plot+=curve(a.curve.map((v,i)=>[x(a.start+i),y(v[n])]),color)
        if(a.curve[tick])plot+='<circle cx="'+x(cursor)+'" cy="'+y(a.curve[tick][n])+'" r="4.5" fill="'+color+'"/>'
      }
      for(const f of a.frames)plot+='<circle cx="'+x(f.t)+'" cy="205" r="3" fill="'+(f.change_mm>1e-6?'#ffce63':'#b7cde2')+'"/>'
      plot+=line(x(cursor),30,x(cursor),200,'#fff','3 3')
      svg.innerHTML=plot
      const v=a.curve[tick]
      $text('read'+j,(v?'Red '+mm(v[0])+' · Green '+mm(v[1]):'Outside this stroke')+' · Lift peak '+mm(a.lift_mm))
    }
    const m=moves[1],last=m?.frames.filter(f=>f.t<=cursor).at(-1)
    const note=!m?'No V124 movement at this step.':!last?'No image yet at this point in the stroke.':
      'Latest RGB-D frame at '+pretty(last.t)+' · '+last.visible+' of 2 neighbors visible. '+(last.seen_mm!=null?'Largest visible drift '+mm(last.seen_mm)+'. ':'')+'Requested offset along the push '+mm(last.axial_mm)+'.'
    const tilt=m?'Peak inclination of the red neighbor '+m.tilt_deg[0].toFixed(2)+'°, green neighbor '+m.tilt_deg[1].toFixed(2)+'°.':'No V124 stroke.'
    const lost=m?.missing.map(i=>['target','red neighbor','green neighbor'][i]).join(', ')
    const score=r.search[k]?.finish?.tip
    const warning=m&&score!=null?' The tilt score was '+score.toFixed(3)+' at '+m.hz+' Hz.':''
    $text('tiltNote',stamp(r,k)+' · '+tilt+warning+(lost?' Pose missing after this push for the '+lost+'.':''))
    $text('releaseNote',stamp(r,k)+' · '+note+' Yellow dots indicate a change in requested offset.')
  }
  function setClock(r,k){
    const moves=r.arms.map(a=>a.timeline[k-1]).filter(Boolean)
    $('clock').min=Math.min(-1,...moves.map(a=>a.start))
    $('clock').max=Math.max(1,...moves.map(a=>a.end))
    $('clock').value=0
    drawTime()
  }
  $('clock').oninput=drawTime
  $('zero').onclick=()=>{$('clock').value=0;drawTime()}
  const complete=layouts.filter(r=>r.errors.length===4)
  const radius=complete.reduce((sum,r)=>sum+r.errors[3][2],0)/complete.length
  const outside=layouts.filter(r=>r.errors.length===4&&r.errors[3][1]>r.errors[3][2])
    .sort((a,b)=>b.errors[3][1]-a.errors[3][1])
  $text('outsideCount','The nominal 90% radius covered '+(spin.windows-outside.length)+' of '+spin.windows+' four-step endpoints. The mean radius was '+radius.toFixed(2)+'°, so even large errors could fall inside.'+(outside.length?' Select a miss to trace its errors in the table above.':''))
  for(const r of outside){
    const button=document.createElement('button')
    button.textContent=title(r)+' · '+r.errors[3][1].toFixed(2)+'°'
    button.onclick=()=>change(layouts.indexOf(r),5)
    $('outsideCases').append(button)
  }
  function forecast(r){
    Array.from($('outsideCases').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(r===outside[i])))
    const end=r.errors[3]
    const first=r.errors.findIndex(e=>e[1]>e[2])
    $text('outsideDetail',title(r)+' · '+(end?'At step four, V123 missed by '+end[1].toFixed(2)+'° with a predicted radius of '+end[2].toFixed(2)+'°.':'The arm stopped before a fourth forecast step could be measured.')+
      (first===-1?'':' The first error outside its radius came at step '+(first+1)+'.'))

    $text('forecastLabel',title(r)+' · target rotation in degrees')
    $('spin').replaceChildren()
    for(const [j,name] of ['V119','V123','90% radius'].entries()){
      const line=cells('spin',[name,...[0,1,2,3].map(i=>r.errors[i]?r.errors[i][j].toFixed(2):'—')])
      if(j===1)r.errors.forEach((e,i)=>{if(e[1]>e[2])line[i+1].className='outside'})
    }
    $('refresh').replaceChildren()
    cells('refresh',['Mean',...study.refresh.map(r=>r.mean_deg.toFixed(2)+'°')])
    cells('refresh',['Below 10°',...study.refresh.map(r=>r.below_ten+'/'+spin.windows)])
    cells('refresh',[title(r),...[0,1,2,3].map(i=>r.restart?r.restart[i].toFixed(2)+'°':'—')])
  }
  let view=0,axis=2
  const buttons=[...document.querySelectorAll('[data-mode]')]
  const axes=[...document.querySelectorAll('[data-axis]')]
  function spinPlot(){
    const r=current(),k=push(),a=r.timing[k]
    $('modes').replaceChildren()
    $text('spinTitle',stamp(r,k)+' · V124')
    for(const b of buttons){
      b.setAttribute('aria-pressed',String(Number(b.dataset.mode)===view))
      b.disabled=!a
    }
    for(const b of axes){b.setAttribute('aria-pressed',String(Number(b.dataset.axis)===axis));b.disabled=!a}
    if(!a){
      $text('spinNote','Choose an executed action after the opening probe.')
      $('profile').innerHTML=label(240,126,'No forecast for this step')
      return
    }
    const bodies=['Target','Red','Green','Orbital']
    for(let j=0;j<3;j++){
      const row=cells('modes',[bodies[j],a.tilt[j].toFixed(3),a.tilt_measured[j].toFixed(3),pct(a.tilt_prob[j][0])])
      if(j===view)for(const item of row)item.className='win96'
    }
    const values=a.angular.map(s=>s[view][axis]),measured=a.angular_measured.map(s=>s[view][axis])
    $text('spinNote',bodies[view]+' · '+['X','Y','Z'][axis]+' component. At peak target angular speed the estimate was '+values[4].toFixed(3)+' and the measurement was '+measured[4].toFixed(3)+' mN·m·s. Target orientation error after this push was '+a.error_deg.toFixed(2)+'°.')
    const bound=1.14*Math.max(.004,...[...values,...measured].map(Math.abs))
    const x=t=>60+t*47.5,y=v=>119-92*v/bound
    let plot=''
    for(const v of [-bound,0,bound]){
      plot+=line(60,y(v),440,y(v),v?'#36516c':'#a5bad5')+label(53,y(v)+4,v.toFixed(2),'end')
    }
    for(const t of [0,2,4,6,8])plot+=label(x(t),236,(t-4)*25+' ms')
    for(const [data,color,mask] of [[values,'#83bfff',false],[measured,'#5ce2b5',true]]){
      const pts=data.map((v,t)=>[x(t),y(v)]).filter((_,t)=>!mask||a.profile_valid[t])
      plot+=curve(pts,color)
      for(const [px,py] of pts)plot+='<circle cx="'+px+'" cy="'+py+'" r="3.5" fill="'+color+'"/>'
    }
    $('profile').innerHTML=plot
  }
  for(const b of buttons)b.onclick=()=>{view=Number(b.dataset.mode);spinPlot()}
  for(const b of axes)b.onclick=()=>{axis=Number(b.dataset.axis);spinPlot()}
  function paint(){
    const r=current(),k=push()
    for(const side of [0,1]){
      pairedScene(study,r,side,k)
      const arm=r.arms[side]
      const move=arm.moves[Math.min(k,arm.moves.length)-1]
      if(move&&(Math.abs(move.drift-20)<.005||Math.abs(move.miss-10)<.005))
        $text('metric'+side,'Error '+mm(move.miss)+' · Peak drift '+mm(move.drift)+' · Lateral '+mm(move.lateral))
    }
    $('back').disabled=k===0
    $('forward').disabled=k===5
    $('number').value=k
    $('linkTrial').href='guard.html?layout='+r.split+'-'+r.case+'&push='+k+'#trials'
    $text('lateral',!k?'Five pushes are available, including the probe.':k===5?'This is the last available push.':(6-k)+' pushes remain at the start of this step.')
    explain(r,k)
    showSafety(r,k)
    setClock(r,k)
    spinPlot()
  }
  function change(i,k=5){
    $('trial').selectedIndex=i
    $('stroke').value=k
    const r=current()
    $('grid').querySelector('[aria-pressed="true"]')?.setAttribute('aria-pressed','false')
    $('start'+i).setAttribute('aria-pressed','true')
    $('source').href=base+r.split+'/full-'+String(r.case).padStart(3,'0')+'.json'
    forecast(r)
    paint()
  }
  pairedGrid({layouts,title,result,labels,colors,totals,change})
  $('trial').onchange=()=>change($('trial').selectedIndex)
  $('stroke').oninput=paint
  for(const [id,d] of [['back',-1],['forward',1]])$(id).onclick=()=>{$('stroke').value=push()+d;paint()}
  const find=(r,fn)=>r.arms[1].timeline.find(fn)?.push
  const recovery=r=>r.search[4]?.queued?4:0
  const brake=r=>find(r,a=>a.frames.some(f=>f.t>=0&&f.change_mm>1e-6))
  const breach=r=>find(r,a=>a.first_crossing!=null)
  const beforeFourth=r=>{const k=breach(r);return k&&k<4?k:0}
  const goalMiss=r=>!r.arms[1].ok&&r.arms[1].peak<=20
  const spent=r=>goalMiss(r)&&r.arms[1].moves.length===5?5:0
  const stopped=r=>goalMiss(r)&&!spent(r)?r.arms[1].moves.length:0
  const count=predicate=>layouts.filter(predicate).length
  $text('failureTypes','Of '+count(r=>!r.arms[1].ok)+' V124 failures, '+count(breach)+' involved excess neighbor motion. '+count(beforeFourth)+' had already crossed the limit before push four. With neighbors inside the limit, '+count(spent)+' missed the goal after five pushes and '+count(stopped)+' stopped early. Choose a group under Find to step through the cases.')
  const tilted=a=>Math.max(...a.tilt_deg)>=5
  const tip=r=>find(r,tilted)
  const trials=layouts.flatMap(r=>r.arms[1].timeline.slice(1).map(a=>({score:r.search[a.push].finish.tip,raised:tilted(a)})))
  const warnings=trials.filter(a=>a.score>=.15)
  $text('warnStats','Across '+trials.length+' actions after the probe, the warning score reached 0.15 on '+warnings.length+'. These warnings covered '+warnings.filter(a=>a.raised).length+' of '+trials.filter(a=>a.raised).length+' actions where a neighbor tilted at least 5°. The score sets a cost and requests 30 Hz sensing. Other risks can also trigger that rate.')
  $text('tiltSummary','A peak tilt of at least 45° occurred on '+lift.tilted+' V124 layouts. '+lift.tilted_at_end+' still had a tilted neighbor at the end. V124 stopped for a missing pose on '+lift.pose_stops+' layouts. The original pass rule measures positions only. The views above are planar projections.')
  const long=r=>r.restart?5:0
  const extreme=r=>[2,3,4,5].find(k=>r.timing[k]?.error_deg>30)
  const early=fn=>r=>[2,3].find(k=>r.search[k]?.guard&&fn(r.search[k].guard))
  const alarm=early(a=>a.alarm),changeCost=early(a=>a.without.changed),actor=early(a=>a.actor.changed)
  const all=layouts.flatMap(r=>[2,3].map(k=>r.search[k]?.guard).filter(Boolean))
  $text('earlyTotals','Among '+all.length+' early pushes, removing both risk and return costs would change '+all.filter(a=>a.without.changed).length+' commands. Removing only the paired policy adjustment would change '+all.filter(a=>a.actor.changed).length+'. These comparisons hold verified candidates fixed. The actual alternative outcomes are unknown.')
  const riskTrials=layouts.flatMap((r,i)=>[2,3].filter(k=>r.search[k]?.guard).map(k=>{
    const q=r.search[k].guard
    return {i,k,p:q.breach,peak:q.peak_mm,actual:detail(r,k).peak_mm,hz:detail(r,k).hz,alarm:q.alarm}
  }))
  const cutoff=$('cutoff')
  let watch=[]
  function thresholds(){
    const limit=Number(cutoff.value)/100
    $('cut').value=cutoff.value+'%'
    const above=q=>q.p>=limit||q.peak>=17
    const danger=q=>q.actual>20
    const notified=riskTrials.filter(above),breaches=riskTrials.filter(danger)
    const detected=notified.filter(danger).length
    if(limit===.2&&riskTrials.some(q=>above(q)!==q.alarm))throw Error('Recorded alarm differs from the published rule')
    watch=breaches.filter(q=>!above(q))
    $('jumpMiss').disabled=!watch.length
    $('resetRule').disabled=limit===.2
    const active=limit===.2
    $text('warningLabel',active?'Executed threshold':'Retrospective threshold')
    $text('missReadout',detected+' of '+breaches.length+' breaches flagged · '+watch.length+' missed · '+(notified.length-detected)+' other alerts')
    $text('burden',notified.length+' warnings across '+riskTrials.length+' second and third pushes. The 17 mm predicted drift trigger stays active at every setting. Franka already used 30 Hz feedback on '+breaches.filter(q=>q.hz===30).length+' of the '+breaches.length+' breaches.')
    const x=p=>45+397*Math.min(p/.5,1)
    const top=Math.max(40,...riskTrials.map(q=>q.actual))
    const y=v=>207-v/top*171
    let svg=''
    for(const v of [0,10,20,30,40]){
      svg+=line(45,y(v),446,y(v),v===20?'#ffce63':'#36516c',v===20?'5 4':'')+label(38,y(v)+4,v,'end')
    }
    svg+=label(45,19,'Measured drift · mm','start')
    for(const p of [0,.1,.2,.3,.4,.5])svg+=label(x(p),228,p===.5?'≥50%':(100*p).toFixed()+'%')
    svg+=line(x(limit),33,x(limit),207,'#fff','4 3')+label(242,249,'Estimated breach risk')
    for(const q of riskTrials){
      const color=danger(q)?(above(q)?'#6aefbd':'#ff886f'):'#98c7ff'
      svg+='<circle cx="'+x(q.p)+'" cy="'+y(q.actual)+'" fill="'+color+'" r="'+(danger(q)?4.3:2.6)+'" opacity="'+(danger(q)?1:.65)+'"><title>'+stamp(layouts[q.i],q.k)+' · '+pct(q.p)+' · '+mm(q.actual)+'</title></circle>'
    }
    $('riskCloud').innerHTML=svg
  }
  cutoff.oninput=thresholds
  $('resetRule').onclick=()=>{cutoff.value=20;thresholds()}
  $('jumpMiss').onclick=()=>{
    const a=watch.find(q=>q.i>$('trial').selectedIndex)||watch[0]
    if(a){change(a.i,a.k);$('early').scrollIntoView({block:'start'})}
  }
  thresholds()
  const groups=[['Every pair',()=>2],['V124 only',r=>result(r)===2?5:0],['V120 only',r=>result(r)===1?5:0],
    ['Breach before push four',beforeFourth],['Five pushes, goal miss only',spent],['Early stop, goal miss only',stopped],
    ['Early drift alarm',alarm],['Early cost changed contact',changeCost],['Policy changed contact',actor],['Early search',r=>[3,4].find(k=>r.search[k]?.active)],['Two-push plan',recovery],['Tilt warning',r=>[2,3,4,5].find(k=>r.search[k]?.finish?.tip>=.15)],
    ['Short retry',r=>[2,3,4,5].find(k=>r.search[k]?.retry)],['Lift correction',brake],
    ['V124 breach',breach],['Neighbor tilt ≥5°',tip],['Breach during lift',r=>find(r,a=>a.first_crossing>0&&a.first_crossing<=a.end)],
    ['Four-step forecast',long],['Single-step error over 30°',extreme]]
  function advance(fn){
    const first=$('trial').selectedIndex
    for(let j=1;j<=layouts.length;j++){
      const i=(first+j)%layouts.length,k=fn(layouts[i])
      if(k){change(i,k);return}
    }
  }
  for(const [i,[name,fn]] of groups.entries()){
    const n=layouts.filter(fn).length
    const opt=new Option(name+' ('+n+')',i)
    opt.disabled=!n
    $('filter').add(opt)
  }
  $('filter').onchange=$('next').onclick=()=>advance(groups[$('filter').selectedIndex][1])
  for(const [id,fn] of [['nextRisk',alarm],['nextChange',changeCost],['nextActor',actor],['findTilt',tip],['nextEarly',recovery],['findBrake',brake],['findBreach',breach],
      ['nextSpin',r=>find(r,a=>a.push>1)],['nextExtreme',extreme],['nextLong',long]]){
    $(id).disabled=!layouts.some(fn)
    $(id).onclick=()=>{
      if(fn===actor||fn===changeCost)rule=fn===actor?'actor':'without'
      advance(fn)
      if(fn===brake||fn===breach){
        const q=detail(current(),push())
        $('clock').value=fn===brake?q.frames.find(f=>f.t>=0&&f.change_mm>1e-6).t:q.first_crossing
        drawTime()
      }
    }
  }
  const filmsUI=document.querySelectorAll('[data-film]'),movie=$('movie')
  function film(key){
    for(const b of filmsUI)b.setAttribute('aria-pressed',String(b.dataset.film===key))
    const file='v124-'+key+'-pair'
    movie.pause()
    movie.src=file+'.mp4'
    movie.poster=file+'.png'
    $('direct').href=file+'.mp4'
    const i=films[key],r=layouts[i]
    $text('filmNote',title(r)+' · '+r.arms.map((a,j)=>(j?'V124':'V120')+' finished '+mm(a.miss)+' from the goal with '+mm(a.peak)+' peak drift.').join(' '))
    const step=study.focus[key]||actor(r)||changeCost(r)||alarm(r)||Math.min(2,r.arms[1].moves.length)
    rule=r.search[step]?.guard?.actor.changed?'actor':'without'
    $('toCase').href=key==='tip'?'#tipEvent':'#trials'
    $text('toCase',key==='tip'?'Inspect the 125 ms before the push ↓':'Inspect this trial ↓')
    $('toCase').onclick=()=>{
      change(i,step)
      if(key==='tip')inspectTip(event.first)
    }
    change(i,step)
  }
  for(const b of filmsUI)b.onclick=()=>film(b.dataset.film)
  const params=new URLSearchParams(location.search)
  const key=params.get('film')
  film(Object.hasOwn(films,key)?key:'action')
  const i=layouts.findIndex(r=>r.split+'-'+r.case===params.get('layout'))
  if(i>=0){
    const stroke=params.get('push')
    change(i,/^[0-5]$/.test(stroke)?Number(stroke):5)
  }
}
startGuard(guard124)
