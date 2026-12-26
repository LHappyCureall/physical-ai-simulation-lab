'use strict'

function startRelay(study) {
  const $=id=>document.getElementById(id)
  const {layouts,primary,controls,films,gate,spin}=study
  const title=r=>r.split[0].toUpperCase()+r.split.slice(1)+' '+String(r.case).padStart(3,'0')
  const result=r=>Number(r.arms[0].ok)+2*Number(r.arms[1].ok)
  const labels=['Neither','V46 only','V92 only','Both']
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
  const names={full:'V92',v46:'V46',norescue:'No retry',nolearn:'No return',nohandoff:'No handoff',norisk:'No risk fee',noworld:'No rotation'}
  for(const [name,data] of [['primary',primary],['controls',controls]]) {
    for(const [tag,row] of Object.entries(data))
      cells(name,[names[tag],row.wins,row.breaches,ms(row.ms)])
  }
  const totals=labels.map((_,i)=>layouts.filter(r=>result(r)===i).length)
  $text('compare','V92 gained '+totals[2]+' layouts and lost '+totals[1]+'.')
  const q=gate.qualification
  $text('decision',names[gate.default]+' was selected. On 12 separate qualification starts V46 passed '+
    q.v46.successes+' and V92 passed '+q.full.successes+'. Promotion also required at least 67 passes on the independent panel, more than V46, with no increase in drift breaches.')
  const checks={qualification:'Qualification wins',qualification_drift:'Qualification drift',
    qualification_latency:'Qualification P95',retention:'Training retention',joint:'Independent wins',
    drift:'Independent drift',latency:'Independent P95',rotation:'Stable rotation'}
  for (const [key,ok] of Object.entries(gate.checks)){
    const row=cells('rules',[checks[key],ok?'Pass':'Hold'])
    row[1].className=ok?'met92':'fail92'
  }
  const ci=gate.rotation.pooled_ci95
  $text('rotation',ci?'On '+spin.windows+' complete windows the V90 mean at step four was '+
    spin.rotation_deg.after.toFixed(2)+'°. Its 95% interval was '+ci.map(v=>v.toFixed(2)+'°').join(' to ')+
    '. Promotion requires at least 30 windows and an upper bound below 10°.':'No complete windows.')
  const path='https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/reference/relay/paired/'
  function scene(r,side,step){
    const trial=r.arms[side]
    const k=Math.min(step,trial.moves.length)
    const pose=trial.poses[k],start=trial.poses[0]
    const shapes=study.tiles[r.split]
    const fill=['#ffcb43','#ff735b','#5ce2b5']
    const points=r.arms.flatMap(a=>a.poses.flat())
    let xmin=-220,xmax=114,ymin=-120,ymax=120
    for(const [x,y] of points) {
      xmin=Math.min(xmin,x-70)
      xmax=Math.max(xmax,x+70)
      ymin=Math.min(ymin,y-70)
      ymax=Math.max(ymax,y+70)
    }
    const scale=Math.min(430/(xmax-xmin),298/(ymax-ymin))
    const group='translate(220,154) scale('+scale+','+-scale+') translate('+(-(xmax+xmin)/2)+','+(-(ymax+ymin)/2)+')'
    let svg='<g transform="'+group+'">'
    for(let i=-10;i<=10;i++)svg+='<path d="M-500 '+i*50+'h1000 M'+50*i+' -500v1000" stroke="#203e59" stroke-width="0.9"/>'
    svg+='<path d="M'+start[0][0]+' '+start[0][1]+'L0 0" fill="none" stroke="#58c7ff" stroke-width="2" stroke-dasharray="5 3"/>'
    for (const j of [1,2,0]){
      const [x,y,angle]=pose[j]
      svg+='<g transform="translate('+x+','+y+') rotate('+angle*180/Math.PI+')" fill="'+fill[j]+'">'
      for (const [a,b] of shapes[j]){
        svg+='<rect x="'+(a-12.8)+'" y="'+(b-12.8)+'" width="25.6" height="25.6" rx="2" stroke="#0c1a28" stroke-width=".65"/>'
      }
      svg+='<path d="M-5 0h15l-4 4m4-4-4-4" fill="none" stroke="#142434" stroke-width="1.8"/></g>'
    }
    for(let j=1;j<3;j++){
      const circle='<circle cx="'+start[j][0]+'" cy="'+start[j][1]+'" r="20" fill="none"'
      svg+=circle+' stroke="#0b1c31" stroke-width="2.5" stroke-dasharray="4 3"/>'
      svg+=circle+' stroke="#fff" stroke-width="1.2" stroke-dasharray="4 3"/>'
    }
    for (let i=0;i<k;i++) {
      const move=trial.moves[i]
      const pts=move.path.map(p=>p.join(',')).join(' ')
      svg+='<polyline points="'+pts+'" fill="none" stroke="#17273a" stroke-width="4"/>'
      svg+='<polyline points="'+pts+'" fill="none" stroke="'+(i===k-1?'#fff':'#aeceff')+'" stroke-width="2"/>'
      svg+='<circle cx="'+move.path[0][0]+'" cy="'+move.path[0][1]+'" r="3" fill="#fff" stroke="#101c30"/>'
    }
    svg+='<circle r="10" fill="none" stroke="#fff" stroke-width="2"/><path d="M0 -14v28M-14 0h28" stroke="#071524" stroke-width="3.6"/><path d="M0 -14v28M-14 0h28" stroke="white" stroke-width="1.5"/></g>'
    svg+='<path d="M16 283v6h'+(scale*50)+'v-6" stroke="#aec1d4" fill="none"/><text x="16" y="279" font-size="11" fill="white">50 mm</text>'
    $('scene'+side).innerHTML=svg
    const distance=k?trial.moves[k-1].miss:trial.initial
    const drift=k?trial.moves[k-1].drift:0
    $text('metric'+side,'Error '+mm(distance)+' · Peak drift '+mm(drift)+' · Lateral '+mm(k?trial.moves[k-1].lateral:0))
    const end=k===trial.moves.length
    $text('verdict'+side,end?(trial.ok?'Pass':trial.peak>20?'Drift breach':'Off goal'):k?'After push '+k:'Reset')
  }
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
      const row=cells('pool',[a.id+1,['Target','Red','Green'][a.body],a.costs.full.toFixed(2),a.costs[term].toFixed(2)])
      if(a===picked)row[2].className='win92'
      if(a===best)row[3].className='win92'
    }
    $text('choice','Franka executed plan '+(picked.id+1)+'. '+(picked===best?'Both rankings chose it.':
      'Rescoring chose plan '+(best.id+1)+(h.changed.includes(term)?' with a different first action.':' with the same first action.')))
    $text('fees','Adjustments to the chosen plan in mm · '+
      ['norisk','noworld','nohandoff','nolearn'].map((name,i)=>{
        const x=picked.costs.full-picked.costs[name]
        return ['Risk','Spin','Handoff','Return'][i]+' '+(x>0?'+':'')+x.toFixed(2)
      }).join(' · '))
  }
  function paint(){
    const r=current(),k=push(),trial=r.arms[1]
    scene(r,0,k)
    scene(r,1,k)
    $('back').disabled=k===0
    $('forward').disabled=k===5
    $('number').value=k
    const query=new URLSearchParams({layout:r.split+'-'+r.case,push:k,term:$('term').value})
    $('linkTrial').href='relay.html?'+query+'#trials'
    const f=r.attempts.find(a=>a.push===k)
    const s=trial.moves[k-1]
    let note=title(r)+' · '+labels[result(r)]+' passed. '
    if(k===0) note+='Both controllers start from the same layout.'
    else if(s)note+='V92 recorded '+s.contacts+' contact onset'+(s.contacts===1?'':'s')+' during push '+k+'.'
    else note+='V92 finished after '+trial.moves.length+' pushes.'
    if(f)note+=' The initial search stopped. A second search '+(f.issued?'found an action.':'found no action.')
    if(trial.ms[k-1]!=null)note+=' Planning took '+ms(trial.ms[k-1])+'.'
    if(r.cross && k>=r.cross.push)note+=' The first drift breach was on push '+r.cross.push+', tick '+r.cross.tick+'.'
    $text('explain',note)
    rank(r,k)
  }
  function change(i,k=5){
    $('trial').selectedIndex=i
    $('stroke').value=k
    const r=current(),a=r.arms[1].second
    $('grid').querySelector('[aria-pressed="true"]')?.setAttribute('aria-pressed','false')
    $('start'+i).setAttribute('aria-pressed','true')
    $('source').href=path+r.split+'/full-'+String(r.case).padStart(3,'0')+'.json'
    $('hazard').replaceChildren()
    $('spin').replaceChildren()
    $text('risk',!a?'The arm did not execute a second push.':'V89 first predicts contact between objects, then estimates drift conditional on contact and on separation. Only the displacement risk and expected peak enter the second-push score.')
    if(a){
      cells('hazard',['Contact',pct(a.contact),a.actual.contact?'Yes':'No'])
      cells('hazard',['Over 20 mm',pct(a.breach),a.actual.breach?'Yes':'No'])
      cells('hazard',['Peak drift',mm(a.drift_mm),mm(a.actual.peak_mm)])
    }
    for(let j=0;j<2;j++)cells('spin',[j?'V90':'V86',...[0,1,2,3].map(t=>r.errors[t]?r.errors[t][j].toFixed(2):'—')])
    paint()
  }
  const groups=new Map()
  layouts.forEach((r,i)=>{
    $('trial').add(new Option(title(r)+' · '+labels[result(r)],i))
    if(!groups.has(r.split)){
      const group=document.createElement('div')
      const name=document.createElement('strong')
      name.textContent=title(r).split(' ')[0]
      group.append(name)
      $('grid').append(group)
      groups.set(r.split,group)
    }
    const btn=document.createElement('button')
    btn.style.backgroundColor=colors[result(r)]
    btn.id='start'+i
    btn.title=title(r)+' · '+labels[result(r)]
    btn.setAttribute('aria-label',btn.title)
    btn.setAttribute('aria-pressed','false')
    btn.onclick=()=>change(i)
    groups.get(r.split).append(btn)
  })
  labels.forEach((label,j)=>{
    const item=document.createElement('span')
    item.style.borderColor=colors[j]
    item.textContent=label+' · '+totals[j]
    $('legend').append(item)
  })
  const budgetMiss=r=>r.arms[1].status==='budget' && !r.arms[1].ok && r.arms[1].peak<=20 && r.arms[1].moves.length===5
  const lateralMiss=r=>budgetMiss(r) && Math.abs(r.arms[1].moves[4].lateral)>10
  const misses=layouts.filter(budgetMiss)
  const driftCount=k=>misses.filter(r=>Math.abs(r.arms[1].moves[k-1].lateral)>10).length
  $text('lateral','V92 used all five pushes without a drift breach but missed the goal in '+misses.length+
    ' layouts. Of these, '+driftCount(2)+' were more than 10 mm off the line after push two and '+driftCount(5)+
    ' after push five. Choose “Lateral misses” to inspect the latter group starting at push two.')
  const filters=[['Every pair',()=>5],['V92 only',r=>result(r)===2?5:0],['V46 only',r=>result(r)===1?5:0],
    ['Lateral misses',r=>lateralMiss(r)?2:0],['Recovery attempted',r=>r.attempts[0]?.push],['First drift breach',r=>r.cross?.push],
    ['Four-step forecast',r=>r.errors.length===4?5:0],['Step four over 30°',r=>r.errors[3]?.[1]>30?5:0]]
  for(const [key,label] of Object.entries({base:'Any action change',norisk:'Risk changed action',noworld:'Rotation changed action',nohandoff:'Handoff changed action',nolearn:'Return changed action'})){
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
    const count=m=>restarts.filter(r=>r[m].joint).length
    const wins=restarts.filter(r=>r.factual.joint && !r.alternative.joint).length
    const losses=restarts.filter(r=>!r.factual.joint && r.alternative.joint).length
    $text('outcomes','Across '+restarts.length+' restarts, the V92 choice passed '+count('factual')+
      ' and the original choice passed '+count('alternative')+'. Only V92 passed in '+wins+
      ' cases. Only the original choice passed in '+losses+'.')
    restarts.forEach((r,i)=>$('restart').add(new Option(title(r)+' · Push '+r.push,i)))
    function showFork(){
      const r=restarts[$('restart').selectedIndex]
      $('observed').replaceChildren()
      for(const [label,key] of [['After push','immediate_mm'],['Final error','final_mm'],['Peak drift','peak_mm'],['Pushes used','live_strokes'],['Outcome','joint']]){
        const format=x=>key==='joint'?(x?'Pass':'Miss'):key==='live_strokes'?String(x):mm(x)
        cells('observed',[label,format(r.factual[key]),format(r.alternative[key])])
      }
      $text('repeat','Primary V92 run · '+(r.archived_pass?'pass':'miss')+
        '. Repeating its command '+(r.factual.joint===r.archived_pass?'kept':'changed')+
        ' that outcome. Largest final position difference across the three bodies · '+mm(r.factual.repeat_final.mm)+'.')
      $('goFork').onclick=()=>{change(layouts.findIndex(l=>l.split===r.split && l.case===r.case),r.push)
        $('term').value='base'
        paint()}
    }
    $('restart').onchange=showFork
    showFork()
  }else $('forks').hidden=true
  if(study.swaps?.length){
    const n=layouts.reduce((sum,r)=>sum+Math.max(0,r.arms[1].moves.length-3),0)
    $text('changed','Across '+n+' executed fourth and fifth pushes, updating the handoff and return model changed '+
      study.swaps.length+' first commands. We replayed every such choice from its saved state.')
    const outcome=arm=>mm(arm.final_mm)+' · '+(arm.joint?'Pass':arm.peak_mm>20?'Breach':'Off goal')
    for(const r of study.swaps)cells('swaps',[title(r)+' · '+r.push,outcome(r.updated),outcome(r.seed)])
  }else $('updates').hidden=true
  const buttons=document.querySelectorAll('[data-film]')
  const movie=$('movie')
  function film(key){
    for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.film===key))
    const file='v92-'+key+'-pair'
    movie.pause()
    movie.src=file+'.mp4'
    movie.poster=file+'.png'
    $('direct').href=file+'.mp4'
    const i=films[key],r=layouts[i]
    $text('filmNote',title(r)+' · '+r.arms.map((a,j)=>(j?'V92':'V46')+' finished '+mm(a.miss)+' from the goal with '+mm(a.peak)+' peak drift.').join(' '))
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
startRelay(relay92)
