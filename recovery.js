'use strict'

function updateStudy88(row,stroke) {
  const $=id=>document.getElementById(id)
  const i=recovery88.layouts.indexOf(row)
  const active=$('grid88').querySelector('[aria-pressed="true"]')
  active?.setAttribute('aria-pressed','false')
  const selected=$('tile88-'+i)
  if(selected) {
    selected.setAttribute('aria-pressed','true')
    $('readout88').textContent=selected.title
  }
  const p=row.forecasts[stroke]
  const chosen=p?.options.find(a=>a.chosen)
  let info=''
  if(stroke===2 && chosen) {
    info='Estimated drift risk '+(100*chosen.hazard).toFixed(1)+'%. The planner sampled '+p.safe+
      ' extra safe-contact proposals. The risk cost was '+chosen.riskCharge.toFixed(2)+' mm.'
    const hit=row.impact
    if(hit) info+=' A separate offline model estimated '+(100*hit.probability).toFixed(1)+
      '% probability of contact between objects. The sensors recorded '+(hit.contact?'contact':'no contact')+
      (hit.breach?' and the drift limit was exceeded.':' and the drift stayed within the limit.')
  } else if(stroke>2 && p) {
    info='The planner proposed '+p.recovery+' recovery strokes. '+
      (chosen?'Recovery changed the cost by '+chosen.recoveryCharge.toFixed(2)+' mm.':'No candidate passed the physical checks.')
  }
  if(chosen?.reserved) info+=' Franka used a reserved stroke.'
  if(row.stop && stroke>=row.stopPush) info+=' The planner stopped outside the goal tolerance with drift still within bounds.'
  if(row.retry && stroke>=row.retry.push) {
    const r=row.retry
    const mm=x=>x.toFixed(2)+' mm'
    info+=' Separate restart on push '+r.push+'. '
    if(r.executed) {
      info+='The extra push changed the error from '+mm(r.before_mm)+' to '+mm(r.final_mm)+
        '. Peak drift including the original approach reached '+mm(r.peak_mm)+'.'
    } else info+='The planner declined the retry ('+r.reason+').'
    if(row.resume) {
      const c=row.resume
      info+=' A second replay with RGB-D feedback used '+c.strokes+' more push'+(c.strokes===1?'':'es')+
        ' and finished '+mm(c.final_mm)+' from the goal. Peak drift was '+mm(c.peak_mm)+'.'
    }
    info+=' The drawing shows the original run.'
  }
  $('danticipate').textContent=info.trim()
}

function atlas88(study,select) {
  const $=id=>document.getElementById(id)
  const title=r=>r.split[0].toUpperCase()+r.split.slice(1)+' '+String(r.index).padStart(3,'0')
  const resultIndex=r=>(r.arms[1].ok?2:0)+(r.arms[0].ok?1:0)
  const modes={
    result:{labels:['Neither','V46 only','V88 only','Both'], colors:['#d7dfea','#c74a2f','#2549e5','#087561'],index:resultIndex},
    risk:{labels:['No second push','Below 10%','10 to <20%','20 to <40%','40% or more'],colors:['#e3e5ee','#79d6c3','#387d7a','#f5b750','#b53c2b'],
      index:r=>r.second==null?0:r.second<.1?1:r.second<.2?2:r.second<.4?3:4},
    impact:{labels:['No second push','Below 25%','25 to <50%','50 to <75%','75% or more'],
      colors:['#e3e5ee','#b4e2ec','#728adb','#52489d','#37165e'],
      index:r=>r.impact?1+Math.min(3,Math.floor(4*r.impact.probability)):0},
    drift:{labels:['No breach','Probe','Push 2','Push 3','Push 4','Push 5'],
      colors:['#d7dfea','#60367a','#b73421','#ef9d27','#276494','#00604f'],index:r=>r.crossing?.push??0}
  }
  const grid=$('grid88')
  function render(){
    const kind=$('color88').value
    const view=modes[kind]
    grid.replaceChildren()
    let row
    const tally=view.labels.map(()=>0)
    study.layouts.forEach((entry,i)=>{
      if(i%27===0){
        row=document.createElement('div')
        const family=document.createElement('span')
        family.textContent=title(entry).split(' ')[0]
        row.append(family)
        grid.append(row)
      }
      const j=view.index(entry)
      tally[j]++
      const b=document.createElement('button')
      b.id='tile88-'+i
      b.style.backgroundColor=view.colors[j]
      b.setAttribute('aria-pressed',String(i===$('dpairPick').selectedIndex))
      b.title=title(entry)+' · '+modes.result.labels[resultIndex(entry)]+' · '+
        (entry.second==null?'No second push':'Second-push risk '+(100*entry.second).toFixed(1)+'%')+' · '+
        (entry.impact?'Contact estimate '+(100*entry.impact.probability).toFixed(1)+'% · ':'')+
        (entry.crossing?'First breach on push '+entry.crossing.push:'No V88 breach')
      b.setAttribute('aria-label',b.title)
      b.onclick=()=>{
        select(i,(kind==='risk'||kind==='impact')?2:kind==='drift'?entry.crossing?.push??5:5)
        $('dtrace88').scrollIntoView({block:'center'})
      }
      row.append(b)
    })
    const summary=$('calibration88')
    const risk=study.breaches
    summary.hidden=kind!=='risk' || !risk
    if(!summary.hidden) summary.textContent='Across '+risk.n+' executed second pushes, '+risk.breaches+
      ' exceeded 20 mm. At a 20% warning threshold the model flagged '+risk.above_threshold+
      ' pushes. It caught '+risk.caught+' breaches and missed '+risk.missed+
      '. This measure includes pushes after an earlier breach.'
    const hits=study.impact
    if(kind==='impact' && hits) {
      summary.hidden=false
      summary.textContent='On push two, sensors recorded contact between objects in '+hits.contacts+' of '+
        hits.count+' runs. In '+hits.contact_only+' of those contacts, neither neighbor crossed the drift limit. '+
        'The offline contact model caught '+hits.true_positive+' contacts with '+hits.false_positive+
        ' false alarms at a 50% threshold. Only the drift score influenced the V88 search.'
    }
    const legend=$('legend88')
    legend.replaceChildren()
    view.labels.forEach((item,j)=>{
      const mark=document.createElement('span')
      mark.style.borderLeftColor=view.colors[j]
      mark.textContent=item+' · '+tally[j]
      legend.append(mark)
    })
    updateStudy88(study.layouts[$('dpairPick').selectedIndex],Number($('dstroke88').value))
  }
  $('color88').onchange=render
  render()
  const {promotion,outcome,rotation}=study
  const {v46,full}=promotion.testing
  const policy=promotion.default==='full'?'V88':'V46'
  const n=outcome.by_push[1]
  $('outcome88').textContent='Push two caused the first breach on '+n.first+' of '+n.at_risk+
    ' V88 layouts still within the limit that attempted it. '+outcome.counts.clean_stop+
    ' runs stopped early outside the goal without a breach.'
  $('selection88').textContent='The automatic review selected '+policy+'.'
  $('policy88').textContent='Both controllers passed 5 of 12 qualification layouts. On the independent test V46 passed '+
    v46.successes+' and V88 passed '+full.successes+'. '+policy+' remains active.'
  const retry=study.retry
  if(retry) $('retry88').textContent='In a separate test, Franka revisited '+retry.attempts+
    ' stops and attempted '+retry.executed+' extra pushes. '+retry.closer+' finished closer and '+
    retry.new_passes+' converted a miss into a pass. Replaying the same starts with visual feedback and replanning gave '+retry.continued_passes+' passes. Use Separate retry to inspect them. These runs do not affect the score.'
  study.layouts.forEach((entry,i)=>{
    if(!entry.retry) return
    const r=entry.retry, c=entry.resume
    const tr=$('resumes88').insertRow()
    const btn=document.createElement('button')
    btn.textContent=title(entry)
    btn.onclick=()=>{
      select(i,r.push)
      $('dtrace88').scrollIntoView({block:'center'})
    }
    tr.insertCell().append(btn)
    tr.insertCell().textContent=r.before_mm.toFixed(2)
    tr.insertCell().textContent=r.executed?r.final_mm.toFixed(2):'—'
    const end=tr.insertCell()
    end.textContent=c?c.final_mm.toFixed(2):'—'
    if(c?.success) end.textContent+=' ✓'
  })
  const checks={qualification:'Qualification wins',drift:'Qualification drift',budget:'Qualification latency',
    retained:'Training retention',placements:'Independent wins',independent_drift:'Independent drift',
    independent_budget:'Independent latency',stable_orientation:'Four-step rotation'}
  for (const [key,pass] of Object.entries(promotion.checks)) {
    const tr=$('checks88').insertRow()
    tr.insertCell().textContent=checks[key]
    const td=tr.insertCell()
    td.textContent=pass?'Pass':'Hold'
    td.className=pass?'met':'hold'
  }
  const range=promotion.rotation.pooled_ci95
  $('rotation88').textContent=range?'On '+rotation.windows+' complete windows, V86 averaged '+rotation.rotation_deg.after.toFixed(2)+
    '° at step four. The 95% interval was '+range.map(x=>x.toFixed(2)+'°').join(' to ')+
    '. Promotion requires at least 30 windows with the upper bound below 10°.':'No complete four-step windows.'
}
