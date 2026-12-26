'use strict'

function startTandem(study) {
  const $=id=>document.getElementById(id)
  const {layouts,primary,controls,films,gate,spin}=study
  const title=r=>r.split[0].toUpperCase()+r.split.slice(1)+' '+String(r.case).padStart(3,'0')
  const result=r=>Number(r.arms[0].ok)+2*Number(r.arms[1].ok)
  const labels=['Neither','V46 only','V100 only','Both']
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
  const names={full:'V100',v46:'V46',nosecond:'Original push 2',nolearn:'No new return',nojoint:'No joint cost',noworld:'No rotation'}
  for(const [name,data] of [['primary',primary],['controls',controls]]) {
    for(const [tag,row] of Object.entries(data))
      cells(name,[names[tag],row.wins,row.breaches,ms(row.ms)])
  }
  const totals=labels.map((_,i)=>layouts.filter(r=>result(r)===i).length)
  $text('compare','V100 gained '+totals[2]+' layouts and lost '+totals[1]+'.')
  const points=p=>(p>0?'+':'')+(p*100).toFixed(2)
  $text('delta','Change in success rate · '+points(study.paired.improvement)+
    ' percentage points. Paired 95% interval from '+study.paired.ci95.map(points).join(' to ')+'.')
  const count=layouts.filter(r=>r.plans[2]?.changed.includes('base')).length
  $text('effect','V100 changed the second command in '+count+' of '+study.joint.full.executed+
    ' executed second pushes relative to the original cost on the same candidates. Use the filters to inspect individual placements and the plan ranking.')
  const q=gate.qualification
  $text('decision',names[gate.default]+' was selected. On 12 separate qualification starts V46 passed '+
    q.v46.successes+' and V100 passed '+q.full.successes+'. Promotion also required at least 76 passes on the independent panel, more than V46, with no increase in drift breaches.')
  const checks={qualification:'Qualification wins',qualification_drift:'Qualification drift',
    qualification_latency:'Qualification P95',retention:'Training retention',joint:'Independent wins',
    drift:'Independent drift',latency:'Independent P95',rotation:'Stable rotation'}
  for (const [key,ok] of Object.entries(gate.checks)){
    const row=cells('rules',[checks[key],ok?'Pass':'Hold'])
    row[1].className=ok?'met96':'fail96'
  }
  const ci=gate.rotation.pooled_ci95
  $text('rotation',ci?'On '+spin.windows+' complete windows the V98 mean at step four was '+
    spin.rotation_deg.after.toFixed(2)+'°. Its 95% interval was '+ci.map(v=>v.toFixed(2)+'°').join(' to ')+
    '. The 90% forecast radius covered '+study.uncertainty['4'].covered+' of these windows. Promotion requires at least 30 windows and an upper bound below 10°.':'No complete windows.')
  const path='https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/reference/tandem/paired/'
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
      const row=cells('pool',[a.id+1,a.side?'Directional':['Target','Red','Green'][a.body],a.costs.full.toFixed(2),a.costs[term].toFixed(2)])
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
    const a=h.fees
    $text('risk',a.world_skipped?
      'The angular fee is capped at ±1 mm. All four score gaps exceeded 2 mm, so the planner skipped the angular forecast.':
      a.radius_deg==null?'Only one candidate passed verification.':
      'First-step rotation forecast · 90% radius '+a.radius_deg.toFixed(2)+'° · chance of error over 30° '+pct(a.tail_prob)+'.')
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
  function paint(){
    const r=current(),k=push(),trial=r.arms[1]
    scene(r,0,k)
    scene(r,1,k)
    $('back').disabled=k===0
    $('forward').disabled=k===5
    $('number').value=k
    const query=new URLSearchParams({layout:r.split+'-'+r.case,push:k,term:$('term').value})
    $('linkTrial').href='tandem.html?'+query+'#trials'
    const s=trial.moves[k-1]
    let note=title(r)+' · '+labels[result(r)]+' passed. '
    if(k===0) note+='Both controllers start from the same layout.'
    else if(s)note+='V100 recorded '+s.contacts+' contact onset'+(s.contacts===1?'':'s')+' during push '+k+'.'
    else note+='V100 finished after '+trial.moves.length+' pushes.'
    if(trial.ms[k-1]!=null)note+=(s?' Planning took ':' Stop decision took ')+ms(trial.ms[k-1])+'.'
    if(r.cross && k>=r.cross.push)note+=' The first drift breach was on push '+r.cross.push+', tick '+r.cross.tick+'.'
    $text('explain',note)
    rank(r,k)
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
      $('candidate').add(new Option('Plan '+(plan.id+1)+' · '+['Target','Red','Green'][plan.body]+(chosen?' · selected':''),plan.id,false,chosen))
    }
    forecast(r)
    $('spin').replaceChildren()
    for(const [j,label] of ['V95','V98','90% radius','P(>30°)'].entries()){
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
  const filters=[['Every pair',()=>2],['V100 only',r=>result(r)===2?5:0],['V46 only',r=>result(r)===1?5:0],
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
    $text('outcomes','Across '+group.pairs+' restored pairs, the alternative gained '+group.gains+
      ' passes and lost '+group.losses+'. Repeating the original command changed the outcome on '+group.repeat_changes+'.')
    $text('why',!test?'V97 favored object switches and small score gaps. Both continuations used V96.':
      r.overruled?'The alternative was the original score winner. Both continuations used V100.':
      'No command reversal here. This additional pair compares two admissible contacts under V100.')
    $('observed').replaceChildren()
    const name=x=>['Target','Red','Green'][x.body]
    cells('observed',['Contact',name(r.factual),name(r.alternative)])
    for(const [label,format] of [['After push 2',x=>mm(x.immediate_mm)],['Final error',x=>mm(x.final_mm)],
      ['Along',x=>mm(Math.abs(x.along_mm[1]))],['Across',x=>mm(Math.abs(x.across_mm[1]))],
      ['Peak drift',x=>mm(x.peak_mm)],['Outcome',x=>x.joint?'Pass':'Miss']]){
      cells('observed',[label,format(r.factual),format(r.alternative)])
    }
    $text('repeat','The archived choice originally '+(r.archived_pass?'passed':'missed')+
      '. The largest final difference in object positions on repeat was '+mm(r.factual.repeat_final.mm)+'.')
    $('goFork').href=test?'#trials':'lateral.html?layout='+r.split+'-'+r.case+'&push=2&term=base#trials'
    $('goFork').onclick=test?()=>{$('term').value='base';change(layouts.findIndex(l=>l.split===r.split&&l.case===r.case),2)}:null
  }
  function chooseSet(){
    $('restart').replaceChildren()
    study[$('set').value].forEach((r,i)=>$('restart').add(new Option(title(r)+' · '+(r.switch?'Object switch':'Same object'),i)))
    showFork()
  }
  $('set').onchange=chooseSet
  $('restart').onchange=showFork
  chooseSet()
  const a=study.joint.full,n=a.predicted
  $text('changed','Replacing the updated model with its initial checkpoint changed '+study.updates+
    ' of '+n+' second commands. Training on the same examples without the direct two-branch gradient changed '+study.gradients+'.')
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
    const file='v100-'+key+'-pair'
    movie.pause()
    movie.src=file+'.mp4'
    movie.poster=file+'.png'
    $('direct').href=file+'.mp4'
    const i=films[key],r=layouts[i]
    $text('filmNote',title(r)+' · '+r.arms.map((a,j)=>(j?'V100':'V46')+' finished '+mm(a.miss)+' from the goal with '+mm(a.peak)+' peak drift.').join(' '))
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
startTandem(tandem100)
