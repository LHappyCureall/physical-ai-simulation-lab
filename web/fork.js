'use strict'

function setupInspector(study,version,folder,prefix) {
  const $ = id => document.getElementById(prefix+id.replace('68',String(version)))
  const labels = filmLabels(study,version)
  $('trialCaption').textContent = labels.low[1]
  const picker = $('option')
  const mm = x => x.toFixed(2)+' mm'
  function projected(points) {
    const map = $('map68').querySelector('g')
    map.querySelector('.forecast')?.remove()
    const el = (parent,tag,attrs) => {
      const node = document.createElementNS('http://www.w3.org/2000/svg',tag)
      for (const [key,value] of Object.entries(attrs)) node.setAttribute(key,value)
      parent.append(node)
      return node
    }
    const group = el(map,'g',{class:'forecast'})
    const line = points.map(p=>p.join(',')).join(' ')
    for(const [stroke,width] of [['#071929',4.2],['#6af6ff',2]]){
      el(group,'polyline',{points:line,'stroke-width':width,'stroke-dasharray':'4 2',fill:'none',stroke})
    }
    for(const [cx,cy] of points.slice(1)) {
      el(group,'circle',{cx,cy,r:4.3,stroke:'#081a31','stroke-width':1.6,fill:'#6af6ff'})
    }
  }
  function show(row,stroke) {
    if (row.error) {
      const cells = $('error').querySelectorAll('td')
      for (let i=0;i<4;i++) {
        const step = row.error[i]
        for (let j=0;j<(version>=80?4:3);j++) {
          const cell = cells[4*j+i]
          cell.textContent = step ? step[j].toFixed(2)+(j===(version>=80?3:2)?' mm':'°') : '—'
          cell.classList.toggle('current',Boolean(step && stroke===i+2))
        }
      }
    }
    const k = Math.min(stroke,Math.max(1,...Object.keys(row.forecasts).map(Number)))
    const forecast = row.forecasts[k]
    if (version>=76) {
      if (version===76) showAccess()
      if (version>=80) renderRanking(k===stroke?forecast:null,k,version)
      if (version>=84) {
        if (version===88) updateStudy88(row,stroke)
        const event = row.crossing
        const note = $('crossing')
        note.hidden = !event || stroke<event.push
        if (!note.hidden) {
          const prediction = event.forecast_mm===null ? 'The probe had no verified prediction.' :
            'The largest first-action prediction was '+mm(event.forecast_mm)+'.'
          note.textContent = 'V'+version+' first crossed 20 mm on push '+event.push+
            ' (tick '+event.tick+', '+event.phase+'). Peak for this push was '+mm(event.peak_mm)+'. '+prediction
        }
      }
      const a = row.approach
      $('arrival').hidden = !a || stroke!==5
      if (a && stroke===5) {
        const err = a.forward_mm===undefined ? 'No fifth push.' :
          'After push 5, V'+version+' ended '+mm(Math.abs(a.forward_mm))+(a.forward_mm<0?' beyond':' short of')+
          ' the goal along the last approach, with '+mm(Math.abs(a.lateral_mm))+' lateral error.'
        const best = a.best_mm===null ? '' : ' Best feasible forecast was '+mm(a.best_mm)+' from the goal.'
        $('arrival').textContent = err+best
      }
    }
    picker.replaceChildren()
    picker.disabled = !forecast?.options.length
    if (picker.disabled) {
      picker.add(new Option(forecast?'No feasible contact':'No forecast'))
      $('search').textContent = forecast ? 'Push '+k+' · '+forecast.ms.toFixed(2)+' ms' : 'Before planning'
      $('estimate').textContent = forecast ? 'The planner stopped.' : stroke<2 ?
        'Franka measures the response to the first push before ranking alternatives.' :
        'There was no further search in this trial.'
      return
    }
    const {options,ms,branches,screened,kept,generated} = forecast
    $('search').textContent = 'Push '+k+' · '+ms.toFixed(2)+' ms. '+options.length+
      ' feasible '+(options.length===1?'plan':'plans')+(screened!==undefined ?
      '. GPU kept '+kept+' of '+screened+' proposals. '+generated+' came from the library before screening.' :
      k===4?' from a search that expanded '+branches+' first actions.':'.')
    options.forEach((plan,i)=>{
      const tag = plan.chosen ? 'Chosen' : 'Option '+(i+1)
      picker.add(new Option(tag+' · '+(plan.body?'neighbor':'target'),i,false,plan.chosen))
    })
    picker.onchange = () => {
      const plan = options[picker.selectedIndex]
      if (version===76 && k===stroke) showAccess(k,forecast,plan)
      const start = row.arms[1].poses[k-1].slice(0,2)
      const guide = plan.guide && $('guide').checked
      projected([start,...(guide ? plan.guide : plan.path)])
      const caption = plan.chosen ? 'Chosen first action.' : 'Alternative, unexecuted plan.'
      $('estimate').textContent = caption+' Predicted error after '+plan.path.length+
        (plan.path.length===1?' push was ':' pushes was ')+mm(guide ? Math.hypot(...plan.guide.at(-1)) : plan.best)+
        (guide ? '. Frozen guide.' : '. Yaw adjustment '+plan.yaw.toFixed(2)+'°.')+
        (plan.world===undefined?'':' World cost change '+mm(plan.world)+'.')+
        (plan.rays===null?'':' '+plan.rays+' of 25 approaches cleared the geometry check for push five.')
    }
    picker.onchange()
  }
  if ($('guide')) $('guide').onchange = () => {if(!picker.disabled)picker.onchange()}
  const select = compareTrials(study,version,folder,labels,show)
  function cycle(id,test,k) {
    const list = study.layouts.map((row,i)=>test(row)?i:-1).filter(i=>i>=0)
    const btn = $(id)
    if (!list.length) {btn.hidden=true; return}
    btn.textContent += ' ('+list.length+')'
    btn.onclick = () => {
      const i = list.find(j=>j>$('pairPick').selectedIndex) ?? list[0]
      select(i,typeof k==='function'?k(study.layouts[i]):k)
    }
  }
  if (version===76) {
    for (const k of [3,4]) cycle('access'+k,r=>r.forecasts[k]?.options.some(p=>p.actual),k)
    cycle('short',r=>r.approach?.outcome==='short',5)
    cycle('blocked',r=>r.forecasts[4]?.options.some(p=>p.actual && p.predicted!==p.actual),4)
    cycle('move',r=>r.arms[1].actions.includes('Neighbor'),r=>r.arms[1].actions.indexOf('Neighbor'))
  }
  if (version>=80) {
    if (study.sweep) setupSweep(study.sweep,select,version)
    if (version===84 && study.interventions) {
      for (const row of study.interventions) {
        const tr = $('interventions').insertRow()
        const btn = document.createElement('button')
        btn.textContent = row.split[0].toUpperCase()+row.split.slice(1)+' '+String(row.case).padStart(3,'0')+' · '+row.push
        btn.onclick = () => {
          $('without').value = row.prior==='v78'?'v78':'nolearn'
          select(row.layout,row.push)
          $('trace68').scrollIntoView({block:'center'})
        }
        tr.insertCell().append(btn)
        for (const shot of [row.deployed,row.previous]) {
          const cell = tr.insertCell()
          cell.textContent = shot.miss_mm.toFixed(1)+' / '+shot.peak_mm.toFixed(1)+(shot.breach?' ↑':'')
          if(shot.breach) cell.className='excess'
        }
      }
    }
    function findChange(mode,row) {
      return [4,3,5,2].find(k=>row.forecasts[k]?.changes?.includes(mode))
    }
    const modes=version===88?
      [['changed','norecover'],['transfer','v82'],['return','nolearn'],['guard','nosafe']]:
      [['changed','bare'],['transfer',version===84?'v78':'v74'],['return','nolearn'],['guard','norisk']]
    for (const [id,mode] of modes){
      cycle(id,r=>findChange(mode,r),row=>{
        $('without').value=mode
        return findChange(mode,row)
      })
    }
    cycle('limit',r=>r.forecasts[4]?.choices,4)
    if (version===88) {
      atlas88(study,select)
      cycle('stopped',r=>r.stop,r=>r.stopPush)
      cycle('retry',r=>r.retry,r=>r.retry.push)
      const reserved=r=>[2,3,4,5].find(k=>r.forecasts[k]?.options.some(o=>o.chosen && o.reserved))
      cycle('reserved',reserved,reserved)
    }
    if (version>=84) cycle('breach',r=>r.crossing,r=>r.crossing.push)
    cycle('short',r=>r.approach?.outcome==='short',5)
    cycle('move',r=>r.arms[1].actions.includes('Neighbor'),r=>r.arms[1].actions.indexOf('Neighbor'))
  }
  cycle('branch',r=>r.forecasts[4]?.branches>0 && r.forecasts[4].options.length>1,4)
  if ($('long')) cycle('long',r=>r.error.length===4,5)
  cycle('rescue',r=>r.finish==='recovered',5)
  cycle('miss',r=>r.arms[1].actions.length===6 && !r.arms[1].ok,5)
  if (study.branches) setupReplay()
  function setupReplay() {
    const replay = $('replay')
    study.branches.forEach(({split,index,push},i)=>{
      const tag = split[0].toUpperCase()+split.slice(1)+' '+String(index).padStart(3,'0')
      replay.add(new Option(tag+(push?' · Push '+push:''),i))
    })
    const clock = $('clock')
    const run = $('run')
    let timer = 0
    function pause(){
      cancelAnimationFrame(timer)
      timer = 0
      run.textContent = 'Replay'
    }
    function drawPair(){
      const {shapes,trials} = study.branches[replay.selectedIndex]
      const t = Number(clock.value)
      $('elapsed').textContent = (t/240).toFixed(2)+' s'
      const extent = Math.max(...trials.flatMap(a=>a.frames.map(f=>Math.max(
        ...[1,2,4,5,7,8].map(i=>Math.abs(f[i]))))))+78
      const scale = 187/extent
      trials.forEach((a,n)=>{
        const ctx = $(n?'alternate':'original').getContext('2d')
        const end = a.frames.at(-1)[0]
        const active = a.frames.filter(frame=>frame[0]<=t)
        const frame = active.at(-1)
        ctx.setTransform(1,0,0,1,0,0)
        ctx.clearRect(0,0,500,440)
        ctx.translate(250,197)
        ctx.scale(scale,-scale)
        ctx.strokeStyle='#1d354e'
        ctx.lineWidth=1.25
        ctx.beginPath()
        for(let x=-250;x<=250;x+=50){
          ctx.moveTo(x,-250);ctx.lineTo(x,250)
          ctx.moveTo(-250,x);ctx.lineTo(250,x)
        }
        ctx.stroke()
        shapes.forEach((cells,j)=>{
          const i=1+j*3
          ctx.save()
          ctx.translate(frame[i],frame[i+1])
          ctx.rotate(frame[i+2]*Math.PI/180)
          ctx.fillStyle=['#ffcf55','#ff806f','#65dcb7'][j]
          ctx.strokeStyle='#0a192d'
          for(const [x,y] of cells){
            ctx.fillRect(x-13,y-13,26,26)
            ctx.strokeRect(x-13,y-13,26,26)
          }
          ctx.restore()
        })
        ctx.beginPath()
        for(const p of active)ctx.lineTo(p[1],p[2])
        ctx.lineWidth=4;ctx.strokeStyle='#0b223d';ctx.stroke()
        ctx.lineWidth=1.7;ctx.strokeStyle='white';ctx.stroke()
        ctx.beginPath();ctx.arc(0,0,10,0,2*Math.PI)
        ctx.lineWidth=4;ctx.strokeStyle='#081427';ctx.stroke()
        ctx.lineWidth=2;ctx.strokeStyle='white';ctx.stroke()
        ctx.setTransform(1,0,0,1,0,0)
        ctx.fillStyle='#0a192d';ctx.fillRect(0,390,500,50)
        ctx.fillStyle='#eef5ff';ctx.font='25px monospace'
        const step=t>=end?'Final':a.bounds?'Push '+(a.push+a.bounds.filter(b=>b<t).length):t<=a.boundary?'Push 4':'Push 5'
        ctx.fillText(step+'  ·  '+mm(Math.hypot(frame[1],frame[2])),24,422)
      })
    }
    clock.oninput = () => {pause();drawPair()}
    run.onclick = () => {
      if(timer){pause();return}
      if(clock.value===clock.max)clock.value=0
      const start=performance.now()-Number(clock.value)/.24
      run.textContent='Pause'
      function tick(now){
        clock.value=Math.round(.24*(now-start))
        drawPair()
        if(clock.value===clock.max)pause()
        else timer=requestAnimationFrame(tick)
      }
      timer=requestAnimationFrame(tick)
    }

    replay.onchange = () => {
      const {split,trials} = study.branches[replay.selectedIndex]
      pause()
      clock.max=Math.max(...trials.map(a=>a.frames.at(-1)[0]))
      clock.value=clock.max
      drawPair()
      const table = $('actuals')
      table.replaceChildren()
      trials.forEach((a,i)=>{
        const line = table.insertRow()
        for(const s of [i?'Alternative':'Original',mm(a.after),mm(a.final),mm(a.drift),a.reward.toFixed(3)]) {
          line.insertCell().textContent = s
        }
      })
      const gain = trials[0].final-trials[1].final
      $('gain').textContent = 'The alternative finished '+mm(Math.abs(gain))+
        (gain>=0?' closer to':' farther from')+' the goal. '+
        (trials.every(t=>t.fifth)?'Both branches used push five.':'At least one branch stopped before push five.')
      $('source').href = 'https://github.com/LHappyCureall/physical-ai-simulation-lab/tree/main/reference/'+folder+'/branches/'+split
    }
    replay.onchange()
  }
  const film = new URLSearchParams(location.search).get('film')
  for(const b of document.querySelectorAll('#'+folder+' [data-movie]')){
    if (version>=80 && ['action','regression'].includes(b.dataset.movie)){
      const i = study.movies[b.dataset.movie]
      const row = study.layouts[i]
      if(row) b.addEventListener('click',()=>{
        const k=[4,5,3,2].find(k=>row.forecasts[k]?.changes?.length)
        const toggles=row.forecasts[k]?.changes
        if(toggles) $('without').value=toggles.includes('bare')?'bare':toggles[0]
        select(i,k??(row.forecasts[4]?.choices?4:5))
      })
    }
    if (version===76 && ['action','regression'].includes(b.dataset.movie)) {
      const i = study.movies[b.dataset.movie]
      if (i===undefined) continue
      const actions = study.layouts[i].arms[1].actions
      const k = [3,4].find(j=>actions[j]==='Neighbor')
      if (k) b.addEventListener('click',()=>select(i,k))
    }
    if (location.hash==='#'+folder && b.dataset.movie===film) b.click()
  }
}

if(typeof fork68!=='undefined') setupInspector(fork68,68,'fork','f')
if (typeof cycle72 !== 'undefined') setupInspector(cycle72,72,'cycle','y')


if (typeof stage76 !== 'undefined') setupInspector(stage76,76,'stage','s')
if (typeof drive80 !== 'undefined') setupInspector(drive80,80,'drive','d')
if (typeof bound84 !== 'undefined') setupInspector(bound84,84,'bound','d')
if (typeof recovery88 !== 'undefined') setupInspector(recovery88,88,'recovery','d')
