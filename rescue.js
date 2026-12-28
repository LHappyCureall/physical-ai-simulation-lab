'use strict'

function startRescue(study) {
  const $=id=>document.getElementById(id)
  const {layouts,primary,controls,films,gate,spin}=study
  const title=r=>r.split[0].toUpperCase()+r.split.slice(1)+' '+String(r.case).padStart(3,'0')
  const result=r=>Number(r.arms[0].ok)+2*Number(r.arms[1].ok)
  const labels=['Neither','V46 only','V112 only','Both']
  const colors=['#d4ddeb','#d15336','#2549e5','#06745e']
  const mm=v=>v.toFixed(2)+' mm'
  const ms=v=>v.toFixed(2)+' ms'
  const pct=v=>(100*v).toFixed(1)+'%'
  const $text=(id,txt)=>{$(id).textContent=txt}
  function cells(id,list){
    const row=$(id).insertRow()
    for(const item of list) row.insertCell().textContent=item
    return row.cells
  }
  const names={full:'V112',v46:'V46',norecovery:'No retry',nolearn:'V108 proposals',norisk:'No spin risk',fixed:'Fixed budget'}
  for(const [name,data] of [['primary',primary],['controls',controls]]) {
    for(const [tag,row] of Object.entries(data))
      cells(name,[names[tag],row.wins,row.breaches,ms(row.ms)])
  }
  const totals=labels.map((_,i)=>layouts.filter(r=>result(r)===i).length)
  $text('compare','V112 passed '+primary.full.wins+' of '+layouts.length+' layouts.')
  const points=p=>(p>0?'+':'')+(p*100).toFixed(2)
  $text('delta','V112 alone passed '+totals[2]+' trials. V46 alone passed '+totals[1]+'. The rate changed by '+points(study.paired.improvement)+
    ' percentage points. Paired 95% interval from '+study.paired.ci95.map(points).join(' to ')+'.')
  const v=study.screen
  $text('effect','On '+study.policy.searches+' second-push searches the controller expanded the search '+v.fallback+' times. The generator proposed '+v.generated+
    ' contacts. '+v.kept+' passed the screen and Franka executed '+study.policy.issued+
    ' of them. The GPU evaluated '+v.cuda+' of '+v.calls+' post-probe searches.')
  const audit=study.audit
  $text('auditSummary','On '+audit.stops+' archived V108 safety stops, '+audit.executed+
    ' short pushes passed review. Final distance improved on '+audit.improved+' layouts. '+
    audit.passes+' reached the goal within the drift limit. Mean distance fell from '+
    mm(audit.prior_mm)+' to '+mm(audit.final_mm)+'.')
  const totals112=study.recovery
  $text('retryTotals','Across the independent test, Franka executed '+totals112.issued+' of '+totals112.retries+
    ' retry searches. '+totals112.closer+' immediately reduced the target distance. Of the '+
    totals112.continued+' layouts with at least one retry action, '+totals112.passed+' passed. The planner requested faster imagery on '+
    totals112.increased_requests+' pushes compared with the earlier rate rule on the same plans.')
  const q=gate.qualification
  $text('decision',names[gate.default]+' was selected. On 12 separate qualification starts V46 passed '+
    q.v46.successes+' and V112 passed '+q.full.successes+'. Promotion also required at least 76 passes on the independent panel, more than V46, with no increase in drift breaches.')
  const checks={qualification:'Qualification wins',qualification_drift:'Qualification drift',
    qualification_latency:'Qualification P95',retention:'Training retention',joint:'Independent wins',
    drift:'Independent drift',latency:'Independent P95',rotation:'Stable rotation'}
  for (const [key,ok] of Object.entries(gate.checks)){
    const row=cells('rules',[checks[key],ok?'Pass':'Hold'])
    row[1].className=ok?'met96':'fail96'
  }
  const ci=gate.rotation.pooled_ci95
  $text('rotation',ci?'On '+spin.windows+' complete windows the V111 mean at step four was '+
    spin.rotation_deg.after.toFixed(2)+'°. Its 95% interval was '+ci.map(v=>v.toFixed(2)+'°').join(' to ')+
    '. The 90% forecast radius covered '+study.uncertainty['4'].covered+' of these windows. Promotion requires at least 30 windows and an upper bound below 10°.':'No complete windows.')
  $text('oracle','Compare the error at the end of five pushes after restarting the forecast at each measured pose. Results cover the same '+spin.windows+' complete trajectories in every column.')
  $('nextLong').onclick=()=>{
    const i=$('trial').selectedIndex
    for(let j=1;j<=layouts.length;j++){
      const idx=(i+j)%layouts.length
      if(layouts[idx].restart){change(idx,5);break}
    }
  }
  const path='https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/reference/rescue/paired/'
  const scene=(r,side,step)=>pairedScene(study,r,side,step)
  const current=()=>layouts[$('trial').selectedIndex]
  const push=()=>Number($('stroke').value)
  function rank(r,k){
    const h=r.plans[k],term=$('term').value
    $('pool').replaceChildren()
    $('term').disabled=!h
    if(!h){
      $text('choice',k===1?'The policies use the same probing rule. Each receives its own RGB-D observation.':k?'No command issued for this push.':'Move the slider to inspect a decision.')
      $text('fees','')
      $text('risk','')
      return
    }
    const picked=h.pool.find(a=>a.id===h.selected)
    const best=h.pool.reduce((a,b)=>a.costs[term]<=b.costs[term]?a:b)
    for(const a of h.pool){
      const row=cells('pool',[a.id+1,(a.generated?'Learned · ':a.side?'Side · ':'')+['Target','Red','Green'][a.body],a.costs.full.toFixed(2),a.costs[term].toFixed(2)])
      if(a===picked)row[2].className='win96'
      if(a===best)row[3].className='win96'
    }
    $text('choice','Franka selected plan '+(picked.id+1)+'. '+(picked===best?'Both rankings chose it.':
      'Rescoring chose plan '+(best.id+1)+(h.changed.includes(term)?' with a different first action.':' with the same first action.')))
    $text('fees','Adjustments to the chosen plan in mm · '+
      ['nojoint','noworld','nolearn'].map((name,i)=>{
        const x=picked.costs.full-picked.costs[name]
        return ['Joint','Spin','Return'][i]+' '+(x>0?'+':'')+x.toFixed(2)
      }).join(' · '))
    const a=h.fees,w=r.traces[k]
    const explain=a.world_skipped?'The ranking was already decided. Franka still evaluated the winner.':
      a.radius_deg==null?'Only one candidate passed verification. Franka evaluated its angular risk.':
      'First-step rotation forecast · 90% radius '+a.radius_deg.toFixed(2)+'° · chance of error over 30° '+pct(a.tail_prob)+'.'
    $text('risk',explain+(w?.current_risk?' This action raised a rotation warning.':''))
  }
  function forecast(r) {
    const menu=$('candidate'), h=r.plans[2]
    const plan=h?.pool[menu.selectedIndex], y=plan?.forecast
    const issued=plan && h.selected===plan.id
    $('bars').replaceChildren()
    $('jump').disabled=!h
    menu.disabled=!h
    if(!y){
      $text('confidence','No second command on this layout.')
      $text('return','No forecast available.')
      return
    }
    const actual=issued?r.actual:null
    const max=1.1*Math.max(21,...y.slice(1,4),...(actual?.slice(1,4)??[]))
    for (const [j,label] of ['Along','Across','Drift'].entries()){
      for(const [tag,score] of [['Forecast',y],['Measured',actual]]){
        const row=document.createElement('div')
        const value=score?.[j+1]
        row.setAttribute('aria-label',tag+' '+label+' '+(score?mm(value):'unavailable'))
        for (const field of [score===y?label:' ','',score?value.toFixed(2):'—']) {
          const el=document.createElement('span')
          if(field)el.textContent=field
          else {
            el.className='bar'
            el.style.setProperty('--distance',100*(value??0)/max+'%')
            el.style.setProperty('--tint',score===y?'#f7c860':'#4ce5bd')
            el.style.setProperty('--ten',(j===2?2000:1000)/max+'%')
          }
          row.append(el)
        }
        $('bars').append(row)
      }
    }
    $text('confidence','Predicted joint pass probability · '+pct(y[0])+'. '+(issued?
      'Franka executed the first command, then replanned as needed. The trial '+(actual[0]?'passed.':'missed.'):'Other plans can share this first command. Measurements appear only for the selected plan.'))
    $text('return','Predicted discounted return '+y[4].toFixed(3)+(issued?' · measured '+actual[4].toFixed(3):''))
  }
  $('jump').onclick=()=>{$('stroke').value='2';paint();$('trials').scrollIntoView()}
  $('candidate').onchange=()=>forecast(current())
  function fan(r){
    const b=r.plans[2]?.batch??r.unissued[2]
    const svg=$('rays')
    svg.replaceChildren()
    const meter = document.querySelector('.supportBar')
    meter.hidden=!b
    $text('support','')
    $text('shadow','')
    if(!b){
      $text('batch','No second command was issued on this start.')
      return
    }
    $text('shadow',r.traces[2]?.retry?'The primary search failed verification. Franka tried a shorter contact.':
      r.supported?'A verified plan began with a learned stroke.':'No verified plan began with a learned stroke.')
    meter.classList.toggle('restore',b.fallback)
    meter.style.setProperty('--cutoff',pct(b.cutoff))
    meter.firstElementChild.style.width=pct(b.support)
    $text('support','Estimated chance of at least one feasible learned plan · '+pct(b.support)+
      '. Expansion threshold · '+pct(b.cutoff)+'.')
    const items=b.proposals, kept=items.filter(p=>p.kept)
    const pose=r.arms[1].poses[1], shapes=study.tiles[r.split]
    const pts=[...pose,...items.flatMap(a=>a.ray),...b.issued,[0,0]]
    const axis=k=>pts.map(p=>p[k])
    const x=axis(0),y=axis(1),mx=(Math.min(...x)+Math.max(...x))/2,my=(Math.min(...y)+Math.max(...y))/2
    const scale=Math.min(424/(Math.max(...x)-Math.min(...x)+120),272/(Math.max(...y)-Math.min(...y)+120))
    let html='<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="white"/></marker></defs>'
    html+='<g transform="translate(220 145) scale('+scale+' '+(-scale)+') translate('+(-mx)+' '+(-my)+')">'
    for(let j=0;j<3;j++){
      const [x,y,theta]=pose[j]
      html+='<g fill="'+['#ffcb43','#ff735b','#5ce2b5'][j]+'" opacity=".64" transform="translate('+x+' '+y+') rotate('+(theta*180/Math.PI)+')">'
      for(const [a,c] of shapes[j])html+='<rect x="'+(a-12.8)+'" y="'+(c-12.8)+'" width="25.6" height="25.6" rx="2" stroke="#10283d"/>'
      html+='</g>'
    }
    html+='<circle r="10" fill="none" stroke="white"/><path stroke="white" d="M-14 0h28M0 -14v28"/>'
    const path=ray=>'M'+ray[0].join(' ')+'L'+ray[1].join(' ')
    for(const a of [...items.filter(p=>!p.kept),...kept]){
      const color=a.kept?'#54f4d8':'#99b3c6'
      html+='<g opacity="'+(a.kept?'.94':'.54')+'"><path d="'+path(a.ray)+'" stroke="'+color+'" stroke-width="1.25"/><circle cx="'+a.ray[1][0]+'" cy="'+a.ray[1][1]+'" r="2.7" fill="'+color+'"/></g>'
    }
    if(b.issued.length)html+='<path d="'+path(b.issued)+'" stroke="#10283d" stroke-width="5"/><path d="'+path(b.issued)+'" stroke="white" stroke-width="2.7" marker-end="url(#arrow)"/>'
    html+='</g>'
    svg.innerHTML=html
    const outcome=!b.issued.length?'No verified plan passed the drift test. Franka stopped.':
      'Franka used a '+(b.selected?'learned':'conventional')+' stroke.'
    $text('batch',(b.fallback?'Low predicted feasibility added eight slots. ':'')+
        kept.length+' of '+items.length+' learned strokes survived screening. The GPU evaluated '+
        b.candidates+' strokes under '+b.hypotheses+' response settings and sent '+b.retained+' to the contact solver. '+outcome)
  }
  const second=r=>r.plans[2]?.batch??r.unissued[2]
  function findNext(test,step){
    const start=$('trial').selectedIndex
    for(let j=1;j<=layouts.length;j++){
      const i=(start+j)%layouts.length
      if(test(layouts[i])){change(i,step(layouts[i]));break}
    }
  }
  const restore=r=>second(r)?.fallback
  const event=r=>r.timing.find(t=>t.onset_measured_ms!=null)
  $('findFallback').onclick=()=>findNext(restore,()=>2)
  $('findFallback').disabled=!layouts.some(restore)
  $('nextEvent').onclick=()=>findNext(event,r=>event(r).push)
  $('nextEvent').disabled=!layouts.some(event)
  function timeline(r,k){
    $('events').replaceChildren()
    const time=t=>t==null?'—':Math.round(t)
    for(const t of r.timing){
      const row=cells('events',['',pct(t.hit_prob),time(t.onset_pred_ms),time(t.onset_measured_ms),time(t.last_measured_ms)])
      const btn=document.createElement('button')
      btn.textContent=t.push
      btn.setAttribute('aria-label','Go to push '+t.push)
      btn.onclick=()=>{$('stroke').value=t.push;paint()}
      row[0].append(btn)
      row[0].parentNode.classList.toggle('active',t.push===k)
    }
    const t=r.timing.find(t=>t.push===k)
    const q=r.traces[k]
    $text('response',q?(q.prior_risk?'Prior angular risk raised the cap by six. ':'')+
       (q.issued?'Requested RGB-D rate during contact · '+q.requested_hz+' Hz. '+
       (q.accelerated?'Risk or recovery increased this request from 7.5 Hz.':''):'The robot stopped.'):'Choose an executed push after the probe.')
    momentum(t)
    progress(q)
  }
  const retry=r=>Object.values(r.traces).find(v=>v.retry)
  $('nextRetry').disabled=!layouts.some(retry)
  $('nextRetry').onclick=()=>findNext(retry,r=>retry(r).push)
  function progress(q) {
    const panel=$('retryPath')
    panel.replaceChildren()
    if(!q){
      $text('retryText','Choose a push after the probe or jump to the next recovery.')
      return
    }
    const prefix=q.retry?'All initial plans failed the drift check. The controller found '+q.proposed+
      ' short approaches and shortlisted '+q.retained+'. ':'The primary search needed no retry. '
    $text('retryText','Push '+q.push+' · '+prefix+(q.issued?'Peak neighbor drift so far · '+mm(q.after_drift_mm)+'.':'Franka held position.'))
    const scale=Math.max(20,q.from_mm,q.to_mm)*1.08
    for(const [label,value] of [['Before',q.from_mm],['After',q.to_mm]]){
      const row=document.createElement('div')
      row.innerHTML='<span>'+label+'</span><div><i></i></div><span>'+mm(value)+'</span>'
      row.querySelector('i').style.width=(100*value/scale)+'%'
      row.style.setProperty('--goal',1000/scale+'%')
      panel.append(row)
    }
  }
  function momentum(t) {
    const svg=$('profile')
    if(!t||!t.profile){
      svg.innerHTML='<text x="225" y="103" text-anchor="middle" fill="#42516b">Choose an executed push after the probe</text>'
      $text('spinTrace','No momentum trace for this step.')
      return
    }
    const a=t.profile,b=t.profile_measured
    const extent=Math.max(.1,...a.map(Math.abs),...b.map(Math.abs))*1.1
    const x=i=>59+i*46,y=v=>96-78*v/extent
    let body=''
    for(const sign of [-1,0,1]){
      const v=extent*sign
      body+='<path d="M59 '+y(v)+'h368" stroke="#c4cfe4"/><text x="49" y="'+(y(v)+4)+'" text-anchor="end">'+v.toFixed(2)+'</text>'
    }
    for(const i of [0,2,4,6,8])body+='<text x="'+x(i)+'" y="199" text-anchor="middle">'+(i-4)*25+' ms</text>'
    for(const [arr,color] of [[a,'#2549e5'],[b,'#04765d']]){
      const samples=arr.flatMap((v,i)=>arr===a||t.profile_valid[i]?[[v,i]]:[])
      body+='<polyline points="'+samples.map(([v,i])=>x(i)+','+y(v)).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="2.6"/>'
      body+=samples.map(([v,i])=>'<circle cx="'+x(i)+'" cy="'+y(v)+'" r="3" fill="'+color+'"/>').join('')
    }
    svg.innerHTML=body
    $text('spinTrace','Push '+t.push+' · At peak angular speed the model predicted '+t.peak.toFixed(3)+
      ' mN·m·s. The simulator measured '+t.peak_measured.toFixed(3)+'. From the previous push, the sensor model estimated '+
      t.sensor_peak.toFixed(3)+' against '+t.sensor_measured.toFixed(3)+' measured.'+(t.profile_complete?'':' The measured line ends at the recording boundaries.'))
  }
  $('firstLearned').onclick=()=>{
    const i=$('trial').selectedIndex
    for(let j=1;j<=layouts.length;j++){
      const idx=(i+j)%layouts.length
      if(layouts[idx].plans[2]?.batch.selected){change(idx,2);break}
    }
  }
  $('firstLearned').disabled=!study.policy.issued
  function paint(){
    const r=current(),k=push(),trial=r.arms[1]
    scene(r,0,k)
    scene(r,1,k)
    $('back').disabled=k===0
    $('forward').disabled=k===5
    $('number').value=k
    const query=new URLSearchParams({layout:r.split+'-'+r.case,push:k,term:$('term').value})
    $('linkTrial').href='rescue.html?'+query+'#trials'
    const s=trial.moves[k-1]
    let note=title(r)+' · '+labels[result(r)]+' passed. '
    if(k===0) note+='Both controllers start from the same layout.'
    else if(s)note+='V112 recorded '+s.contacts+' contact onset'+(s.contacts===1?'':'s')+' during push '+k+'.'
    else if(r.unissued[k])note+='V112 stopped before push '+k+'. No verified plan stayed within the 20 mm drift limit. The target was still '+mm(trial.miss)+' from the goal.'
    else note+='V112 finished after '+trial.moves.length+' pushes.'
    if(trial.ms[k-1]!=null)note+=(s?' Planning took ':' Stop decision took ')+ms(trial.ms[k-1])+'.'
    if(r.cross && k>=r.cross.push)note+=' The first drift breach was on push '+r.cross.push+', tick '+r.cross.tick+'.'
    $text('explain',note)
    rank(r,k)
    timeline(r,k)
  }
  function change(i,k=5){
    $('trial').selectedIndex=i
    $('stroke').value=k
    const r=current()
    $('grid').querySelector('[aria-pressed="true"]')?.setAttribute('aria-pressed','false')
    $('start'+i).setAttribute('aria-pressed','true')
    $('source').href=path+r.split+'/full-'+String(r.case).padStart(3,'0')+'.json'
    $('candidate').replaceChildren()
    for(const plan of r.plans[2]?.pool??[]){
      const chosen=plan.id===r.plans[2].selected
      $('candidate').add(new Option('Plan '+(plan.id+1)+' · '+['Target','Red','Green'][plan.body]+(plan.generated?' · learned':'')+(chosen?' · selected':''),plan.id,false,chosen))
    }
    forecast(r)
    fan(r)
    $('refresh').replaceChildren()
    cells('refresh',['Mean',...study.refresh.map(r=>r.mean_deg.toFixed(2)+'°')])
    cells('refresh',['Below 10°',...study.refresh.map(r=>r.below_ten+'/'+spin.windows)])
    cells('refresh',[title(r),...[0,1,2,3].map(i=>r.restart?r.restart[i].toFixed(2)+'°':'—')])
    $('spin').replaceChildren()
    for(const [j,label] of ['V106','V111','90% radius','P(>30°)'].entries()){
      const tr=cells('spin',[label,...[0,1,2,3].map(t=>!r.errors[t]?'—':j===3?pct(r.errors[t][j]):r.errors[t][j].toFixed(2))])
      if(j===1)r.errors.forEach((e,t)=>{if(e[1]>e[2])tr[1+t].className='outside'})
    }
    paint()
  }
  pairedGrid({layouts,title,result,labels,colors,totals,change})
  const postProbe=layouts.filter(r=>r.plans[2])
  const moved=postProbe.filter(r=>r.plans[2].pool.find(e=>e.id===r.plans[2].selected).body!==0)
  const skipped=layouts.flatMap(r=>Object.values(r.plans)).filter(p=>p.fees.world_skipped).length
  $text('lateral','Franka chose a neighbor on '+moved.length+' second pushes and the target on '+
    (postProbe.length-moved.length)+'. Across all pushes the cost gap ruled out an angular change of winner '+skipped+' times.')
  const filters=[['Every pair',()=>2],['V112 only',r=>result(r)===2?5:0],['V46 only',r=>result(r)===1?5:0],
    ['No verified trajectory',r=>[2,3,4,5].find(k=>r.unissued[k])],
    ['Recovery attempted',r=>retry(r)?.push],
    ['Recovery executed',r=>Object.values(r.traces).find(q=>q.retry&&q.issued)?.push],
    ['Feasibility reserve',r=>restore(r)?2:0],
    ['RGB-D rate raised',r=>Object.values(r.traces).find(q=>q.accelerated)?.push],
    ['Winner warning after shortcut',r=>Object.values(r.traces).find(q=>q.current_risk&&q.source==='shortcut')?.push],
    ['Extra risk budget',r=>[3,4,5].find(k=>(r.plans[k]?.batch??r.unissued[k])?.cautious)],
    ['Contact at onset',r=>r.timing.find(t=>t.onset_measured_ms!=null&&t.onset_measured_ms<=0)?.push],
    ['Learned contact executed',r=>r.plans[2]?.batch.selected?2:0],
    ['Second command changed',r=>r.plans[2]?.changed.includes('base')?2:0,'base'],
    ['Neighbor on push two',r=>moved.includes(r)?2:0],['First drift breach',r=>r.cross?.push],
    ['Confident miss',r=>r.plans[2]?.fees.forecast[0]>.75&&!r.arms[1].ok?2:0],
    ['Four-step forecast',r=>r.errors.length===4?5:0],['Step four over 30°',r=>r.errors[3]?.[1]>30?5:0]]
  for(const [key,label] of Object.entries({base:'Any action change',nojoint:'Joint cost changed action',noworld:'Rotation changed action',nolearn:'Return changed action'})){
    filters.push([label,r=>[2,3,4,5].find(k=>r.plans[k]?.changed.includes(key)),key])
  }
  const options=filters.map(([label,find,key],idx)=>{
    const cases=layouts.map((r,i)=>[i,find(r)]).filter(([,k])=>k)
    const option=new Option(label+' ('+cases.length+')',idx)
    option.disabled=!cases.length
    $('filter').add(option)
    return {cases,key}
  })
  function next(){
    const {cases,key}=options[$('filter').selectedIndex]
    if(key)$('term').value=key
    const pair=cases.find(([i])=>i>$('trial').selectedIndex)??cases[0]
    if(pair)change(...pair)
  }
  $('filter').onchange=$('next').onclick=next
  $('trial').onchange=()=>change($('trial').selectedIndex)
  $('term').onchange=paint
  $('stroke').oninput=paint
  for(const [id,offset] of [['back',-1],['forward',1]])$(id).onclick=()=>{$('stroke').value=push()+offset;paint()}
  function showFork(){
    const test=$('set').value==='forks'
    const r=study[$('set').value][$('restart').selectedIndex]
    const group=test?study.audit:study.learning
    const table=$('restartTable')
    table.caption.textContent=test?'From a recorded safety stop':'Two continuations from the same restored pose'
    const heads=table.tHead.rows[0].cells
    heads[1].textContent=test?'V108 stop':'Selected'
    heads[2].textContent=test?'V109 retry':'Alternative'
    $('observed').replaceChildren()
    $('goFork').href='anchor.html?layout='+r.split+'-'+r.case+'&push='+(test?r.push:2)+'&term=base#trials'
    if(test){
      $text('outcomes',title(r)+' · Push '+r.push+' · '+(r.executed?'The shorter contact passed verification.':'The shorter search also found no safe command.'))
      $text('why','The original stop and its continuation share the same recorded prefix. The five-push budget stays fixed.')
      cells('observed',['Final distance',mm(r.prior_mm),mm(r.final_mm)])
      cells('observed',['Peak drift',mm(r.prior_peak_mm),mm(r.peak_mm)])
      cells('observed',['Outcome','Miss',r.joint?'Pass':'Miss'])
      $text('repeat',r.executed?'The robot executed '+r.live_strokes+' more pushes. Distance immediately after the short push was '+mm(r.immediate_mm)+'.':'With no verified action, the original result stands.')
      return
    }
    $text('outcomes','Across '+group.pairs+' restored pairs, the alternative gained '+group.gains+
      ' passes and lost '+group.losses+'. Repeating the original command changed the outcome on '+group.repeat_changes+'.')
    $text('why','Both branches continued with the V108 policy. Their observed returns supplied V110 training data.')
    const name=x=>['Target','Red','Green'][x.body]
    cells('observed',['Contact',name(r.factual),name(r.alternative)])
    for(const [label,format] of [['After push 2',x=>mm(x.immediate_mm)],['Final error',x=>mm(x.final_mm)],
      ['Along',x=>mm(Math.abs(x.along_mm[1]))],['Across',x=>mm(Math.abs(x.across_mm[1]))],
      ['Peak drift',x=>mm(x.peak_mm)],['Outcome',x=>x.joint?'Pass':'Miss']]){
      cells('observed',[label,format(r.factual),format(r.alternative)])
    }
    $text('repeat','The archived choice originally '+(r.archived_pass?'passed':'missed')+
      '. The largest final difference in object positions on repeat was '+mm(r.factual.repeat_final.mm)+'.')
  }
  function chooseSet(){
    $('restart').replaceChildren()
    study[$('set').value].forEach((r,i)=>$('restart').add(new Option(title(r)+' · '+($('set').value==='forks'?'Push '+r.push:r.switch?'Object switch':'Same object'),i)))
    showFork()
  }
  $('set').onchange=chooseSet
  $('restart').onchange=showFork
  chooseSet()
  const a=study.joint.full,n=a.predicted
  $text('changed','Of the '+study.policy.issued+' learned contacts Franka executed, '+
    study.policy.seed.selected_unmatched+' had no close match in the V108 generator and '+
    study.policy.clone.selected_unmatched+' had no match in the control trained without paired updates.')
  const sample=postProbe.map(r=>r.plans[2].fees.forecast)
  cells('measured',['Joint pass',pct(a.observed_rate),pct(a.predicted_rate)])
  for(const [j,label] of ['Along','Across','Peak drift','Return'].entries()){
    const format=j===3?x=>x.toFixed(3):mm
    const avg=items=>format(items.reduce((t,row)=>t+row[j+1],0)/items.length)
    cells('measured',[label,avg(postProbe.map(r=>r.actual)),avg(sample)])
  }
  $text('brier','Brier score '+a.brier.toFixed(3)+' over '+n+' forecasts. Lower values mean lower squared probability error. Distance rows use mean absolute magnitudes.')
  const buttons=document.querySelectorAll('[data-film]')
  const movie=$('movie')
  function film(key){
    for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.film===key))
    const file='v112-'+key+'-pair'
    movie.pause()
    movie.src=file+'.mp4'
    movie.poster=file+'.png'
    $('direct').href=file+'.mp4'
    const i=films[key],r=layouts[i]
    $text('filmNote',title(r)+' · '+(key==='retry'?'Largest immediate gain among four short retries. Both arms exceeded the drift limit. ':'')+r.arms.map((a,j)=>(j?'V112':'V46')+' finished '+mm(a.miss)+' from the goal with '+mm(a.peak)+' peak drift.').join(' '))
    $('toCase').onclick=()=>change(i,2)
    change(i,2)
  }
  for(const b of buttons)b.onclick=()=>film(b.dataset.film)
  const params=new URLSearchParams(location.search)
  const key=params.get('film')
  film(Object.hasOwn(films,key)?key:'action')
  const i=layouts.findIndex(r=>r.split+'-'+r.case===params.get('layout'))
  if(i>=0){
    const term=params.get('term')
    if(Array.from($('term').options).some(o=>o.value===term))$('term').value=term
    const stroke=params.get('push')
    change(i,/^[0-5]$/.test(stroke)?Number(stroke):5)
  }
}
startRescue(rescue112)
