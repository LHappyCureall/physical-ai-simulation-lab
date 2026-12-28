'use strict'

function startReserve(study) {
  const $=id=>document.getElementById(id)
  const {layouts,primary,controls,films,gate,spin}=study
  const title=r=>r.split[0].toUpperCase()+r.split.slice(1)+' '+String(r.case).padStart(3,'0')
  const result=r=>Number(r.arms[0].ok)+2*Number(r.arms[1].ok)
  const labels=['Neither','V112 only','V116 only','Both']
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
  const names={full:'V116',v46:'V46',v112:'V112',noearly:'No early',nolift:'No lift',norisk:'No spin',fixed:'Fixed'}
  for(const [name,data] of [['primary',primary],['controls',controls]]) {
    for(const [tag,row] of Object.entries(data))
      cells(name,[names[tag],row.wins,row.breaches,ms(row.ms)])
  }
  const totals=labels.map((_,i)=>layouts.filter(r=>result(r)===i).length)
  $text('compare','V116 passed '+primary.full.wins+' of '+layouts.length+' layouts ('+pct(primary.full.wins/layouts.length)+').')
  const points=p=>(p>0?'+':'')+(p*100).toFixed(2)
  $text('delta','V116 alone passed '+totals[2]+' trials. V112 alone passed '+totals[1]+'. The rate changed by '+points(study.paired.improvement)+
    ' percentage points. Paired 95% interval from '+study.paired.ci95.map(points).join(' to ')+'.')
  for(const [name,x] of Object.entries(study.funnel)){
    cells('funnel',[name[0].toUpperCase()+name.slice(1),...['triggered','proposed','kept','reviewed','feasible','issued'].map(k=>x[k])])
  }
  const early=study.early
  $text('effect','Franka expanded the contact search on '+early.calls+' third or fourth pushes, then used an extra contact '+early.issued+' times. Choose a layout and move the slider to follow both arms.')
  $text('reachSummary','The early contacts were chosen on '+early.used+' layouts. Of those, '+early.passed+' passed. These starts were selected by the model, so this comparison cannot isolate the effect of early recovery.')
  const qualification=gate.qualification
  $text('decision',names[gate.default]+(gate.default==='v46'?' remains the default.':' earned promotion.')+' On 12 qualification layouts V112 passed '+qualification.v112.successes+' and V116 passed '+qualification.full.successes+'. Independent promotion requires at least 82 passes, more than V112, no additional drift breaches and planning P95 below 80 ms.')
  const checks={qualification:'Qualification wins',qualification_drift:'Qualification drift',
    qualification_latency:'Qualification P95',retention:'Training retention',joint:'Independent wins',
    drift:'Independent drift',latency:'Independent P95',rotation:'Stable rotation'}
  for (const [key,ok] of Object.entries(gate.checks)){
    const row=cells('rules',[checks[key],ok?'Pass':'Hold'])
    row[1].className=ok?'met96':'fail96'
  }

  const ci=gate.rotation.pooled_ci95
  $text('rotation',ci?'Across '+spin.windows+' complete sequences the four-step mean for V115 was '+spin.rotation_deg.after.toFixed(2)+'° (95% interval '+ci.map(x=>x.toFixed(2)+'°').join(' to ')+'). Promotion needs at least 30 windows and an upper bound below 10°.':'No complete windows.')
  $text('refreshNote','Each column compares the same '+spin.windows+' final orientations. Changing the start also changes how many actions remain.')
  const lift=study.release.full
  $text('releaseSummary','During lift the V116 camera supplied '+lift.release_frames+' frames. Both neighbors were visible on '+lift.release_both_visible+' frames. The controller changed the requested offset '+lift.release_changed+' times across '+lift.release_changed_actions+' actions. A changed request alone cannot establish whether a breach was prevented.')
  const base='https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/reference/reserve/paired/'
  const current=()=>layouts[$('trial').selectedIndex]
  const push=()=>Number($('stroke').value)
  const stamp=(r,k)=>title(r)+' · '+(k?'Push '+k:'Reset')
  const detail=(r,k)=>r.arms[1].timeline[k-1]
  const directions=['Negative','Unresolved','Positive']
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
    let summary='Check reachability on push three or four. The estimates use only completed movements.'
    if(info){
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
    const note=!m?'No V116 movement at this step.':!last?'No image yet at this point in the stroke.':
      'Latest RGB-D frame at '+pretty(last.t)+' · '+last.visible+' of 2 neighbors visible. '+(last.seen_mm!=null?'Largest visible drift '+mm(last.seen_mm)+'. ':'')+'Requested offset along the push '+mm(last.axial_mm)+'.'
    const tilt=m?'Peak inclination of the red neighbor '+m.tilt_deg[0].toFixed(2)+'°, green neighbor '+m.tilt_deg[1].toFixed(2)+'°.':'No V116 stroke.'
    const lost=m?.missing.map(i=>['target','red neighbor','green neighbor'][i]).join(', ')
    $text('tiltNote',stamp(r,k)+' · '+tilt+(lost?' Pose missing after this push for the '+lost+'.':''))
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
  const outside=layouts.filter(r=>r.errors.length===4&&r.errors[3][1]>r.errors[3][2])
    .sort((a,b)=>b.errors[3][1]-a.errors[3][1])
  $text('outsideCount','The nominal 90% radius covered '+(spin.windows-outside.length)+' of '+spin.windows+' four-step endpoints. Select a miss to trace its errors in the table above.')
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
    $text('outsideDetail',title(r)+' · '+(end?'At step four, V115 missed by '+end[1].toFixed(2)+'° with a predicted radius of '+end[2].toFixed(2)+'°.':'The arm stopped before a fourth forecast step could be measured.')+
      (first===-1?'':' The first error outside its radius came at step '+(first+1)+'.'))

    $text('forecastLabel',title(r)+' · target rotation in degrees')
    $('spin').replaceChildren()
    for(const [j,name] of ['V111','V115','90% radius'].entries()){
      const line=cells('spin',[name,...[0,1,2,3].map(i=>r.errors[i]?r.errors[i][j].toFixed(2):'—')])
      if(j===1)r.errors.forEach((e,i)=>{if(e[1]>e[2])line[i+1].className='outside'})
    }
    $('refresh').replaceChildren()
    cells('refresh',['Mean',...study.refresh.map(r=>r.mean_deg.toFixed(2)+'°')])
    cells('refresh',['Below 10°',...study.refresh.map(r=>r.below_ten+'/'+spin.windows)])
    cells('refresh',[title(r),...[0,1,2,3].map(i=>r.restart?r.restart[i].toFixed(2)+'°':'—')])
  }
  let view=3
  const buttons=[...document.querySelectorAll('[data-mode]')]
  function spinPlot(){
    const r=current(),k=push(),a=r.timing[k]
    $('modes').replaceChildren()
    $text('spinTitle',stamp(r,k)+' · V116')
    for(const b of buttons){
      b.setAttribute('aria-pressed',String(Number(b.dataset.mode)===view))
      b.disabled=!a
    }
    if(!a){
      $text('spinNote','Choose an executed action after the opening probe.')
      $('profile').innerHTML=label(240,126,'No forecast for this step')
      return
    }
    for(const [j,name] of directions.entries()){
      const row=cells('modes',[name,pct(a.mode_prob[j]),a.mode_peak[j].toFixed(3),a.mode_error_deg[j].toFixed(2)+'°'])
      if(j===view)for(const item of row)item.className='win96'
    }
    $text('spinNote','The most likely direction was '+directions[a.predicted_mode].toLowerCase()+'. The measured direction was '+directions[a.measured_mode].toLowerCase()+'. The combined forecast missed by '+a.error_deg.toFixed(2)+'°. Its estimated chance of an error above 30° was '+pct(a.tail_prob)+'.')
    const bound=1.14*Math.max(.05,...[...a.profile,...a.profile_measured,...a.mode_profile.flat()].map(Math.abs))
    const x=t=>60+t*47.5,y=v=>119-92*v/bound
    let plot=''
    for(const v of [-bound,0,bound]){
      plot+=line(60,y(v),440,y(v),v?'#36516c':'#a5bad5')+label(53,y(v)+4,v.toFixed(2),'end')
    }
    for(const t of [0,2,4,6,8])plot+=label(x(t),236,(t-4)*25+' ms')
    const values=view===3?a.profile:a.mode_profile[view]
    for(const [data,color,measured] of [[values,'#83bfff',false],[a.profile_measured,'#5ce2b5',true]]){
      const pts=data.map((v,t)=>[x(t),y(v)]).filter((_,t)=>!measured||a.profile_valid[t])
      plot+=curve(pts,color)
      for(const [px,py] of pts)plot+='<circle cx="'+px+'" cy="'+py+'" r="3.5" fill="'+color+'"/>'
    }
    $('profile').innerHTML=plot
  }
  for(const b of buttons)b.onclick=()=>{view=Number(b.dataset.mode);spinPlot()}
  function paint(){
    const r=current(),k=push()
    for(const side of [0,1])pairedScene(study,r,side,k)
    $('back').disabled=k===0
    $('forward').disabled=k===5
    $('number').value=k
    $('linkTrial').href='reserve.html?layout='+r.split+'-'+r.case+'&push='+k+'#trials'
    $text('lateral',!k?'Five pushes are available, including the probe.':k===5?'This is the last available push.':(6-k)+' pushes remain at the start of this step.')
    explain(r,k)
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
  const recovery=r=>find(r,a=>a.early)
  const brake=r=>find(r,a=>a.frames.some(f=>f.t>=0&&f.change_mm>1e-6))
  const breach=r=>find(r,a=>a.first_crossing!=null)
  const tip=r=>find(r,a=>Math.max(...a.tilt_deg)>=45)
  $text('tiltSummary','A peak tilt of at least 45° occurred on '+lift.tilted+' V116 layouts. '+lift.tilted_at_end+' still had a tilted neighbor at the end. V116 stopped for a missing pose on '+lift.pose_stops+' layouts. We added this diagnostic after observing a tipped object. The original pass rule measures positions only. The views above are planar projections.')
  const long=r=>r.restart?5:0
  const extreme=r=>[2,3,4,5].find(k=>r.timing[k]?.error_deg>30)
  const groups=[['Every pair',()=>2],['V116 only',r=>result(r)===2?5:0],['V112 only',r=>result(r)===1?5:0],
    ['Early search',r=>[3,4].find(k=>r.search[k]?.active)],['Early contact',recovery],
    ['Short retry',r=>[2,3,4,5].find(k=>r.search[k]?.retry)],['Lift correction',brake],
    ['V116 breach',breach],['Neighbor tilt ≥45°',tip],['Breach during lift',r=>find(r,a=>a.first_crossing>0&&a.first_crossing<=a.end)],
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
  for(const [id,fn] of [['findTilt',tip],['nextEarly',recovery],['findBrake',brake],['findBreach',breach],
      ['nextSpin',r=>find(r,a=>a.push>1)],['nextExtreme',extreme],['nextLong',long]]){
    $(id).disabled=!layouts.some(fn)
    $(id).onclick=()=>{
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
    const file='v116-'+key+'-pair'
    movie.pause()
    movie.src=file+'.mp4'
    movie.poster=file+'.png'
    $('direct').href=file+'.mp4'
    const i=films[key],r=layouts[i]
    $text('filmNote',title(r)+' · '+r.arms.map((a,j)=>(j?'V116':'V112')+' finished '+mm(a.miss)+' from the goal with '+mm(a.peak)+' peak drift.').join(' '))
    const step=recovery(r)||breach(r)||Math.min(3,r.arms[1].moves.length)
    $('toCase').onclick=()=>change(i,step)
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
startReserve(reserve116)
