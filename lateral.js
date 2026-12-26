'use strict'

function startLateral(study) {
  const $=id=>document.getElementById(id)
  const {layouts,primary,controls,films,gate,spin}=study
  const title=r=>r.split[0].toUpperCase()+r.split.slice(1)+' '+String(r.case).padStart(3,'0')
  const result=r=>Number(r.arms[0].ok)+2*Number(r.arms[1].ok)
  const labels=['Neither','V46 only','V96 only','Both']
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
  const names={full:'V96',v46:'V46',noside:'No side pool',nolearn:'No return',nolateral:'No lateral fee',noworld:'No rotation'}
  for(const [name,data] of [['primary',primary],['controls',controls]]) {
    for(const [tag,row] of Object.entries(data))
      cells(name,[names[tag],row.wins,row.breaches,ms(row.ms)])
  }
  const totals=labels.map((_,i)=>layouts.filter(r=>result(r)===i).length)
  $text('compare','V96 gained '+totals[2]+' layouts and lost '+totals[1]+'.')
  const points=p=>(p>0?'+':'')+(p*100).toFixed(2)
  $text('delta','Change in success rate · '+points(study.paired.improvement)+
    ' percentage points. Paired 95% interval from '+study.paired.ci95.map(points).join(' to ')+'.')
  $text('effect','Mean final lateral error was '+mm(study.offset[0])+' for V46 and '+mm(study.offset[1])+
    ' for V96. Of the '+study.direction.used+' new directional commands that the arm executed, '+
    study.direction.reduced+' brought the target closer to the line.')
  const q=gate.qualification
  $text('decision',names[gate.default]+' was selected. On 12 separate qualification starts V46 passed '+
    q.v46.successes+' and V96 passed '+q.full.successes+'. Promotion also required at least 76 passes on the independent panel, more than V46, with no increase in drift breaches.')
  const checks={qualification:'Qualification wins',qualification_drift:'Qualification drift',
    qualification_latency:'Qualification P95',retention:'Training retention',joint:'Independent wins',
    drift:'Independent drift',latency:'Independent P95',rotation:'Stable rotation'}
  for (const [key,ok] of Object.entries(gate.checks)){
    const row=cells('rules',[checks[key],ok?'Pass':'Hold'])
    row[1].className=ok?'met96':'fail96'
  }
  const ci=gate.rotation.pooled_ci95
  $text('rotation',ci?'On '+spin.windows+' complete windows the V95 mean at step four was '+
    spin.rotation_deg.after.toFixed(2)+'°. Its 95% interval was '+ci.map(v=>v.toFixed(2)+'°').join(' to ')+
    '. The 90% forecast radius covered '+study.uncertainty['4'].covered+' of these windows. Promotion requires at least 30 windows and an upper bound below 10°.':'No complete windows.')
  const path='https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/reference/lateral/paired/'
  const scene=(r,side,step)=>pairedScene(study,r,side,step)
  const current=()=>layouts[$('trial').selectedIndex]
  const push=()=>Number($('stroke').value)
  function rank(r,k){
    const h=r.plans[k],term=$('term').value
    $('pool').replaceChildren()
    $('term').disabled=!h
    if(!h){
      $text('choice',k===1?'The probe is shared by both policies.':k?'No command issued for this push.':'Move the slider to inspect a decision.')
      $text('fees','')
      return
    }
    const picked=h.pool.find(a=>a.id===h.selected)
    const best=h.pool.reduce((a,b)=>a.costs[term]<=b.costs[term]?a:b)
    for(const a of h.pool){
      const row=cells('pool',[a.id+1,a.side?'Directional':['Target','Red','Green'][a.body],a.costs.full.toFixed(2),a.costs[term].toFixed(2)])
      if(a===picked)row[2].className='win96'
      if(a===best)row[3].className='win96'
    }
    $text('choice','Franka executed plan '+(picked.id+1)+'. '+(picked===best?'Both rankings chose it.':
      'Rescoring chose plan '+(best.id+1)+(h.changed.includes(term)?' with a different first action.':' with the same first action.')))
    $text('fees','Adjustments to the chosen plan in mm · '+
      ['nolateral','noworld','nolearn'].map((name,i)=>{
        const x=picked.costs.full-picked.costs[name]
        return ['Lateral','Spin','Return'][i]+' '+(x>0?'+':'')+x.toFixed(2)
      }).join(' · '))
  }
  function lateral(r,k){
    const trial=r.arms[1],h=r.plans[k],s=trial.moves[k-1]
    const rows=[['Before',k>1?trial.moves[k-2]?.lateral:0,'#8fbbe8'],
      ['Solver',h?.nominal,'#c5c9fa'],['V93',h?.fees.lateral_mm,'#ffcc58'],
      ['Measured',s?.lateral,'#46eac0']]
    const max=Math.max(12,...rows.map(d=>Math.abs(d[1]??0)))*1.08
    $('bars').replaceChildren()
    for (const [label,value,color] of rows) {
      const tr=document.createElement('div')
      const distance=Math.abs(value??0)
      for (const field of [label,'',value==null?'—':distance.toFixed(2)]) {
        const el=document.createElement('span')
        if(field)el.textContent=field
        else {
          el.className='bar'
          el.style.setProperty('--distance',100*distance/max+'%')
          el.style.setProperty('--tint',color)
          el.style.setProperty('--ten',1000/max+'%')
        }
        tr.append(el)
      }
      $('bars').append(tr)
    }
    const valid=h&&k>=3
    const picked=valid?h.pool.find(a=>a.id===h.selected):null
    $text('risk',k<3?'V46 and V96 share the first two steps. Find a directional contact or choose a later push to inspect a prediction.':
      !h?'No contact was issued at this stage.':h.side_count+' new contacts passed geometry screening. '+
      h.pool.filter(f=>f.side).length+' directional plans passed physics review. The controller chose '+
      (picked.side?'a directional':'a standard')+' action.')
    const change=valid?Math.abs(rows[0][1])-Math.abs(s.lateral):null
    $text('crossNote',!valid?'Dashes indicate an unavailable prediction or action.':
      'After push '+k+' the absolute lateral error '+(change>=0?'fell by ':'rose by ')+mm(Math.abs(change))+
      '. The V93 forecast missed by '+mm(Math.abs(h.fees.lateral_mm-Math.abs(s.lateral)))+'.')
  }
  function paint(){
    const r=current(),k=push(),trial=r.arms[1]
    scene(r,0,k)
    scene(r,1,k)
    $('back').disabled=k===0
    $('forward').disabled=k===5
    $('number').value=k
    const query=new URLSearchParams({layout:r.split+'-'+r.case,push:k,term:$('term').value})
    $('linkTrial').href='lateral.html?'+query+'#trials'
    lateral(r,k)
    const s=trial.moves[k-1]
    let note=title(r)+' · '+labels[result(r)]+' passed. '
    if(k===0) note+='Both controllers start from the same layout.'
    else if(s)note+='V96 recorded '+s.contacts+' contact onset'+(s.contacts===1?'':'s')+' during push '+k+'.'
    else note+='V96 finished after '+trial.moves.length+' pushes.'
    if(trial.ms[k-1]!=null)note+=' Planning took '+ms(trial.ms[k-1])+'.'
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
    $('spin').replaceChildren()
    for(const [j,label] of ['V90','V95','90% radius','P(>30°)'].entries()){
      const tr=cells('spin',[label,...[0,1,2,3].map(t=>!r.errors[t]?'—':j===3?pct(r.errors[t][j]):r.errors[t][j].toFixed(2))])
      if(j===1)r.errors.forEach((e,t)=>{if(e[1]>e[2])tr[1+t].className='outside'})
    }
    paint()
  }
  pairedGrid({layouts,title,result,labels,colors,totals,change})
  const budgetMiss=r=>r.arms[1].status==='budget' && !r.arms[1].ok && r.arms[1].peak<=20 && r.arms[1].moves.length===5
  const lateralMiss=r=>budgetMiss(r) && Math.abs(r.arms[1].moves[4].lateral)>10
  const misses=layouts.filter(budgetMiss)
  const driftCount=k=>misses.filter(r=>Math.abs(r.arms[1].moves[k-1].lateral)>10).length
  $text('lateral','V96 used all five pushes without a drift breach but missed the goal in '+misses.length+
    ' layouts. Of these, '+driftCount(2)+' were more than 10 mm off the line after push two and '+driftCount(5)+
    ' after push five. Choose “Lateral misses” to inspect the latter group starting at push two.')
  const filters=[['Every pair',()=>5],['V96 only',r=>result(r)===2?5:0],['V46 only',r=>result(r)===1?5:0],
    ['Lateral misses',r=>lateralMiss(r)?2:0],['Directional contact',r=>[3,4,5].find(k=>r.plans[k]?.fees.side)],['First drift breach',r=>r.cross?.push],
    ['Four-step forecast',r=>r.errors.length===4?5:0],['Step four over 30°',r=>r.errors[3]?.[1]>30?5:0]]
  for(const [key,label] of Object.entries({base:'Any action change',nolateral:'Lateral score changed action',noworld:'Rotation changed action',nolearn:'Return changed action'})){
    filters.push([label,r=>[4,5,2,3].find(k=>r.plans[k]?.changed.includes(key)),key])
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
  if(study.forks?.length){
    const restarts=study.forks
    const {directional,standard}=study.by_source
    $text('outcomes','Across '+restarts.length+' restarts, directional contacts passed '+directional.passes+
      ' and standard contacts passed '+standard.passes+'. They reduced lateral error immediately in '+
      directional.reduced+' and '+standard.reduced+' trials, respectively.')
    restarts.forEach((r,i)=>$('restart').add(new Option(title(r)+' · Push '+r.push,i)))
    function showFork(){
      const r=restarts[$('restart').selectedIndex]
      $('observed').replaceChildren()
      const name=x=>x.side?'Directional':'Standard'
      cells('observed',['Contact',name(r.factual),name(r.alternative)])
      for(const [label,key] of [['Lateral before','before_mm'],['Lateral after','after_mm'],['Final error','final_mm'],['Peak drift','peak_mm'],['Pushes used','live_strokes'],['Outcome','joint']]){
        const format=x=>key==='joint'?(x?'Pass':'Miss'):key==='live_strokes'?String(x):mm(x)
        cells('observed',[label,format(r.factual[key]),format(r.alternative[key])])
      }
      $text('repeat','Primary V96 run · '+(r.archived_pass?'pass':'miss')+
        '. Repeating its command '+(r.factual.joint===r.archived_pass?'kept':'changed')+
        ' that outcome. Largest final position difference across the three bodies · '+mm(r.factual.repeat_final.mm)+'.')
      $('goFork').onclick=()=>{change(layouts.findIndex(l=>l.split===r.split && l.case===r.case),r.push)
        $('term').value='base'
        paint()}
    }
    $('restart').onchange=showFork
    showFork()
  }else $('forks').hidden=true
  const outcome=arm=>mm(arm.final_mm)+' · '+(arm.joint?'Pass':arm.peak_mm>20?'Breach':'Off goal')
  if(study.swaps?.length){
    const n=layouts.reduce((sum,r)=>sum+Math.max(0,r.arms[1].moves.length-2),0)
    $text('changed','Across '+n+' executed late pushes, updating the lateral and return model changed '+
      study.updates+' first commands. We tested '+study.swaps.length+' of them, at most one per push and family.')
    for(const r of study.swaps)cells('swaps',[title(r)+' · '+r.push,outcome(r.updated),outcome(r.seed)])
  }else $('updates').hidden=true
  if(study.contrasts?.length){
    $text('gradientNote','Removing the direct branch gradient changed '+study.gradients+
      ' commands. We restored the earliest disagreement in each of '+study.contrasts.length+' layouts.')
    for(const r of study.contrasts)cells('gradients',[title(r)+' · '+r.push,outcome(r.trained),outcome(r.control)])
  }else $('controlsStudy').hidden=true
  const buttons=document.querySelectorAll('[data-film]')
  const movie=$('movie')
  function film(key){
    for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.film===key))
    const file='v96-'+key+'-pair'
    movie.pause()
    movie.src=file+'.mp4'
    movie.poster=file+'.png'
    $('direct').href=file+'.mp4'
    const i=films[key],r=layouts[i]
    $text('filmNote',title(r)+' · '+r.arms.map((a,j)=>(j?'V96':'V46')+' finished '+mm(a.miss)+' from the goal with '+mm(a.peak)+' peak drift.').join(' '))
    $('toCase').onclick=()=>change(i)
    change(i)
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
startLateral(lateral96)
