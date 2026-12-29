'use strict'
function startFocus(study){
 const $=id=>document.getElementById(id)
 const text=(id,value)=>{$(id).textContent=value}
 const {layouts,primary,paired,gate,focus,risk,films}=study
 const mm=x=>x.toFixed(2)+' mm'
 const deg=x=>x.toFixed(2)+'°'
 const pct=x=>(100*x).toFixed(2)+'%'
 const ms=x=>x.toFixed(2)+' ms'
 const title=r=>r.split[0].toUpperCase()+r.split.slice(1)+' '+String(r.case).padStart(3,'0')
 const names={full:'V132',v128:'V128',v46:'V46',nosync:'No burst',nofast:'Full search',noview:'Overhead only',noservo:'Prior servo',notail:'V127 spin',nolearn:'No V130 fee'}
 const result=r=>Number(r.arms[0].ok)+2*Number(r.arms[1].ok)
 const labels=['Neither','V128 only','V132 only','Both']
 const colors=['#d4ddeb','#d15336','#2549e5','#06745e']
 const totals=labels.map((_,i)=>layouts.filter(r=>result(r)===i).length)
 const row=(id,items)=>{
   const r=$(id).insertRow()
   for(const v of items)r.insertCell().textContent=v
   return r
 }
 const list=(id,items)=>{
   $(id).replaceChildren()
   for(const a of items)row(id,a)
 }
 const metric=(x,n)=>x+' of '+n
 for(const [id,d] of [['primary',primary],['controls',study.controls]]){
   for(const [m,s] of Object.entries(d))row(id,[names[m],s.wins,s.breaches,ms(s.ms)])
 }
 text('compare','V132 passed '+metric(primary.full.wins,layouts.length)+' layouts ('+pct(primary.full.wins/layouts.length)+').')
 text('delta',paired.gained+' gains and '+paired.lost+' regressions. Joint success changed by '+(paired.success.improvement*100).toFixed(2)+' percentage points. The paired 95% interval runs from '+paired.success.ci95.map(x=>(100*x).toFixed(2)).join(' to ')+'. Exact paired p = '+paired.exact_mcnemar_p.toFixed(3)+'.')
 const current=focus.by_mode.full,previous=focus.by_mode.v128
 const bodies=['Target','Red neighbor','Green neighbor']
 const pre=current.preflight,servo=current.servo
 const raw='https://github.com/LHappyCureall/physical-ai-simulation-lab/'
 text('bodyCount','Each square is one layout. Both policies share a physical first push and the same goal. Compare the positions after each push, or select a square to inspect its camera images.')
 text('coverage','Across '+pre.frames+' V132 approaches, the second camera supplied '+pre.gained+' poses missing overhead, including '+pre.recovered_target+' target poses. All three objects were visible in '+pre.complete_before+' overhead views and '+pre.complete_after+' combined views.')
 text('second','The second planning call took '+ms(previous.calls[1].p95_ms)+' at P95 under V128 and '+ms(current.calls[1].p95_ms)+' under V132. The fast path removes duplicate angular predictions and limits deeper search. Image acquisition and registration fall outside this budget.')
 current.calls.forEach((c,i)=>{
   const r=row('calls',[i+1,previous.calls[i].count?ms(previous.calls[i].p95_ms):'—',c.count?ms(c.p95_ms):'—',c.slow+' / '+c.count])
   if(c.count&&c.p95_ms>=80)r.cells[2].className='alert132'
 })
 const micro=x=>x===null?'—':x.toFixed(3)+' mm'
 list('tracking',[
   ['Mean XY before burst',micro(current.top_error_mm.mean)],
   ['Mean XY after fusion',micro(current.error_mm.mean)],
   ['P95 before → after',micro(current.top_error_mm.p95)+' → '+micro(current.error_mm.p95)],
   ['Hover sensing P95',ms(pre.ms_p95)],
   ['Servo sensing P95',ms(servo.ms_p95)],
   ['Servo poses restored',servo.gained],
   ['Proposals changed by V130',current.changed_proposals]
 ])
 text('fineCount','V132 changed the prior servo request at '+current.fine.frames+' of '+servo.frames+' feedback instants across '+current.fine.layouts+' layouts. This comparison holds the observed pose and earlier applied request fixed.')
 const rules={qualification:'Pass at least 6 of 12 and match or beat V128',qualification_drift:'No extra qualification breaches',
   qualification_latency:'Qualification P95 below 80 ms',retention:'Retain earlier policy performance',
   joint:'Pass at least 82 of 108 and beat V128',drift:'No extra test breaches',
   latency:'Test P95 below 80 ms',rotation:'At least 30 four-step windows and upper bound below 10°'}
 for(const [k,v] of Object.entries(gate.checks)){
   const r=row('rules',[rules[k],v?'Pass':'Fail'])
   r.cells[1].className=v?'met96':'fail96'
 }
 text('verdict','The deployment rule selects '+names[gate.default]+'. On 12 separate qualification layouts, V132 passed '+gate.qualification.full.successes+' and V128 passed '+gate.qualification.v128.successes+'. The table below uses another 12 layouts shared across seven policies.')
 const fourth=risk.all[3],ci=gate.rotation.pooled_ci95
 text('spin',fourth.windows?'V131 averaged '+deg(fourth.current.mean)+' over '+fourth.windows+' complete four-push sequences. The 95% interval runs from '+ci.map(deg).join(' to ')+'. Shorter runs cannot contribute a fourth prediction.':'No complete four-push sequence was available.')
 function riskTable(){
   const h=Number($('horizon').value)
   const sample=risk[$('group').value][h-1]
   text('riskNote',sample.windows+' windows in '+sample.layouts+' layouts')
   $('risks').replaceChildren()
   $('bins').replaceChildren()
   if(!sample.windows){
     text('riskText','No matching windows.')
     return
   }
   for(const [version,key] of [['v127','earlier'],['v131','current']]){
     const a=sample.risk[version]
     row('risks',[version.toUpperCase(),deg(sample[key].mean),a.predicted.toFixed(2),a.observed])
   }
   const now=sample.risk.v131
   for(const b of now.bins){
     const r=row('bins',[Math.round(b.lower*100)+'–'+Math.round(b.upper*100)+'%',b.n,b.n?pct(b.predicted/b.n):'—',b.n?pct(b.observed/b.n):'—'])
     if(b.observed>b.predicted)r.className='alert132'
   }
   text('riskText','Tinted rows show underestimation. The V131 Brier score is '+now.brier.toFixed(4)+'. Small bins give noisy frequency estimates.')
 }
 $('group').onchange=$('horizon').onchange=riskTable
 riskTable()

 let selected=-1,step=2,views=[],samples=[],channel='rgb',serial=0
 const active=()=>layouts[selected]
 const cache={}
 window.focusFrames={}
 function frames(family){
   if(!cache[family])cache[family]=new Promise((resolve,reject)=>{
     const js=document.createElement('script')
     js.src='focus-'+family+'.js'
     js.onload=()=>resolve(window.focusFrames[family])
     js.onerror=reject
     document.head.append(js)
   })
   return cache[family]
 }
 const sensors=[$('top'),$('side')]
 const depths=[null,null]
 for(const [j,c] of sensors.entries()){
   c.onpointermove=c.onpointerdown=e=>{
     const z=depths[j]
     if(!z)return
     const b=c.getBoundingClientRect()
     const x=Math.floor((e.clientX-b.left)*c.width/b.width),y=Math.floor((e.clientY-b.top)*c.height/b.height)
     if(x<0||y<0||x>=c.width||y>=c.height)return
     const n=z[y*c.width+x]
     text('range'+j,'Pixel ('+x+', '+y+') · '+(n?n+' mm':'no return'))
   }
 }
 async function exposure(f,j,id){
   const c=sensors[j],ctx=c.getContext('2d')
   const blank='blank'+j
   c.hidden=true
   depths[j]=null
   text('range'+j,'')
   if(!f||j===1&&!f.requested){
     text(blank,!f?'No approach image at this step.':'All poses visible overhead.')
     text('range'+j,j?'No second view requested':'Choose a later approach')
     return
   }
   text(blank,'Loading recorded exposure…')
   try{
     const [rgb,bits]=(await frames(active().split))[f.frame][j]
     if(id!==serial)return
     let depth=null
     if(typeof DecompressionStream==='function'){
       const bytes=Uint8Array.from(atob(bits),v=>v.charCodeAt(0))
       const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'))
       const buffer=await new Response(stream).arrayBuffer()
       if(id!==serial)return
       depth=new Uint16Array(buffer)
       if(depth.length!==c.width*c.height)throw Error('Unexpected depth shape')
     }
     if(channel==='rgb'){
       const img=new Image()
       img.src='data:image/jpeg;base64,'+rgb
       await img.decode()
       if(id!==serial)return
       if(img.width!==c.width||img.height!==c.height)throw Error('Unexpected image size')
       ctx.drawImage(img,0,0)
     }else if(depth){
       const map=ctx.createImageData(c.width,c.height)
       for(let i=0;i<depth.length;i++){
         const d=depth[i]
         const t=d?Math.sqrt(Math.max(0,Math.min(1,j?(1020-d)/710:(820-d)/420))):0
         map.data[4*i]=9+224*t*t
         map.data[4*i+1]=25+213*Math.min(1,t*1.48)
         map.data[4*i+2]=46+185*Math.min(1,t*1.92)
         map.data[4*i+3]=255
       }
       ctx.putImageData(map,0,0)
     }else{
       text(blank,'This browser needs DecompressionStream for depth.')
       return
     }
     depths[j]=depth
     c.hidden=false
     text(blank,'')
     text('range'+j,c.width+' × '+c.height+(depth?' · Tap to measure':' · RGB'))
   }catch(e){
     if(id===serial)text(blank,'Could not load this exposure. Check the data files.')
   }
 }
 function showView(){
   const f=views[$('attempt').selectedIndex]
   const id=++serial
   for(const b of document.querySelectorAll('[data-sensor]')){
     b.setAttribute('aria-pressed',String(channel===b.dataset.sensor))
     b.disabled=!f
   }
   for(const j of [0,1])exposure(f,j,id)
   text('clock',title(active())+' · Push '+step+(f?' · Tick '+f.tick:''))
   text('camTop',f?f.primary+' / 3 poses':'—')
   text('camSide',!f?'—':f.requested?'+'+f.gained+' recovered':'Idle')
   text('restored',f?f.retreat?'Withdraw and reassess':'Approach accepted':'No descent check')
   list('poses',f?bodies.map((name,j)=>{
     const i=f.recovered.indexOf(j)
     return [name,i>=0?'Oblique':f.visible[j]?'Overhead':'Unresolved',i<0?'—':mm(f.recovered_xyz_mm[i]),i<0?'—':deg(f.recovered_deg[i])]
   }):[])
 }
 for(const b of document.querySelectorAll('[data-sensor]'))b.onclick=()=>{channel=b.dataset.sensor;showView()}
 $('attempt').onchange=showView

 function plot(){
   const f=samples[Number($('sample').value)]
   $('feedback').hidden=!f
   text('quality',f?.gained?'Recovered pose errors at this servo tick · '+f.recovered.map((body,j)=>bodies[body]+' '+mm(f.recovered_xyz_mm[j])+' / '+deg(f.recovered_deg[j])).join(' · '):'')
   $('quality').classList.toggle('alert132',!!f&&(f.recovered_xyz_mm.some(x=>x>4)||f.recovered_deg.some(x=>x>30)))
   text('servoStep',title(active())+' · Push '+step)
   if(!f){
     text('fine','No feedback sample was recorded during this step.')
     return
   }
   const x=t=>samples.length===1?240:42+400*(t-samples[0].tick)/(samples[samples.length-1].tick-samples[0].tick)
   const y=v=>64-5*v
   let svg='<g font-size="12" fill="#46566b">'
   for(const n of [-10,0,10])svg+='<path d="M38 '+y(n)+'h407" stroke="#cdd4df"/><text x="6" y="'+(y(n)+4)+'">'+n+'</text>'
   svg+='<path d="M'+x(f.tick)+' 6v116" stroke="#122141" stroke-dasharray="3 3"/>'
   for(const [k,c] of [['along','#2549e5'],['left','#06745e']]){
     const points=samples.map(v=>x(v.tick)+','+y(v[k]))
     svg+='<polyline points="'+points.join(' ')+'" fill="none" stroke="'+c+'" stroke-width="2.5"/>'
     for(const v of samples)svg+='<circle cx="'+x(v.tick)+'" cy="'+y(v[k])+'" r="'+(v===f?4:2)+'" fill="'+c+'"/>'
   }
   $('signal').innerHTML=svg+'<text x="42" y="144" fill="#2549e5">Along '+mm(f.along)+'</text><text x="238" y="144" fill="#06745e">Left '+mm(f.left)+'</text></g>'
   text('fine','Tick '+f.tick+' · '+(f.lift?'Lift':'Push')+' · '+f.valid_poses+' of 3 poses, '+f.gained+' recovered. The graph shows the total visual correction. Compared with the prior servo at this instant, fine control added '+mm(f.fine_along_mm)+' along and '+mm(f.fine_left_mm)+' left.')
 }
 $('sample').oninput=plot
 function change(i,k=5,which=0){
   if(selected>=0)$('start'+selected).setAttribute('aria-pressed','false')
   selected=i
   step=k
   $('trial').value=String(i)
   $('start'+i).setAttribute('aria-pressed','true')
   const r=active(),q=r.search[k]
   for(let j=0;j<2;j++)pairedScene(study,r,j,k)
   $('stroke').value=k
   $('back').disabled=k===0
   $('forward').disabled=k===5
   text('step',k)
   const path='reference/focus/paired/'+r.split+'/full-'+String(r.case).padStart(3,'0')
   $('raw').href=raw+'blob/main/'+path+'.json'
   $('rawView').href=raw+'blob/main/'+path+'.npz'
   $('linkTrial').href='?layout='+r.split+'-'+r.case+'&push='+k+'#trials'
   const details=k===0?'Initial positions.':k===1?'Both arms share the recorded probe.':q?
      'V132 evaluated '+q.tested+' candidates and verified '+q.verified+'. '+(q.issued&&q.issued.length?'The command targeted the '+bodies[q.body].toLowerCase()+'.':'No push issued.')+
      (q.proposal!==q.without?' The V130 fee changed the proposed queue.':''):'V132 has no search at this step.'
   const time=r.arms.map((a,j)=>(j?'V132':'V128')+' '+(a.ms[k-1]===undefined?'—':ms(a.ms[k-1]))).join(' · ')
   text('decision',title(r)+' · '+details+(k?' Planning '+time+'.':''))
   const p=r.probe
   text('probe','After the probe the target XY error went from '+micro(p.top_error_mm[0])+' to '+micro(p.error_mm[0])+' after fusing three overhead frames.')
   views=r.views.filter(v=>v.stroke+1===step)
   $('attempt').replaceChildren(...views.map((v,j)=>new Option((j+1)+' · Tick '+v.tick,j)))
   $('attempt').disabled=!views.length
   if(views.length)$('attempt').selectedIndex=which
   showView()
   samples=r.feedback.filter(v=>v.stroke+1===step)
   $('sample').max=Math.max(0,samples.length-1)
   const amp=v=>Math.hypot(v.fine_along_mm,v.fine_left_mm)
   $('sample').value=samples.reduce((j,v,i)=>amp(v)>amp(samples[j])?i:j,0)
   plot()
   const e=r.errors[k-2]
   text('sampleRisk',title(r)+' · '+(e?'After '+(k-1)+' post-probe pushes, V131 predicted '+pct(e.tail_prob)+' risk. Its actual angular error was '+deg(e.rotation_after_deg)+' versus '+deg(e.rotation_reference_deg)+' for V127.':'Select a completed post-probe push in the layout explorer to see its error.'))
 }
 pairedGrid({layouts,title,result,labels,colors,totals,change})
 $('trial').onchange=()=>change(Number($('trial').value),step)
 $('stroke').oninput=()=>change(selected,Number($('stroke').value))
 $('back').onclick=()=>change(selected,Math.max(0,step-1))
 $('forward').onclick=()=>change(selected,Math.min(5,step+1))
 const filters=[
   ...labels.map((label,i)=>[label,r=>result(r)===i?5:null]),
   ['Slow second call',r=>r.arms[1].ms[1]>=80?2:null],
   ['Fine steering',r=>r.feedback.find(f=>Math.hypot(f.fine_along_mm,f.fine_left_mm)>1e-6)?.stroke+1||null],
   ['Extreme rotation',r=>{const i=r.errors.findIndex(e=>e.rotation_after_deg>30);return i<0?null:i+2}],
   ['Fourth prediction',r=>r.errors.length===4?5:null]
 ]
 for(const [label,fn] of filters)if(layouts.some(fn))$('filter').add(new Option(label,filters.findIndex(v=>v[1]===fn)))
 $('next').onclick=()=>{
   const fn=filters[Number($('filter').value)][1]
   for(let j=1;j<=layouts.length;j++){
     const i=(selected+j)%layouts.length,k=fn(layouts[i])
     if(k!==null){change(i,k);return}
   }
 }
 const allViews=layouts.flatMap((r,i)=>r.views.map(f=>({f,i})))
 for(const [id,fn] of [['nextTarget',f=>f.recovered.includes(0)],['nextBlind',f=>f.valid_poses<3]]){
   const subset=allViews.filter(v=>fn(v.f))
   $(id).disabled=!subset.length
   $(id).onclick=()=>{
     const tick=views[$('attempt').selectedIndex]?.tick??0
     const {f,i}=subset.find(v=>v.i>selected||(v.i===selected&&v.f.tick>tick))||subset[0]
     change(i,f.stroke+1,layouts[i].views.filter(v=>v.stroke===f.stroke).indexOf(f))
   }
 }
 // Score-only errors locate an example for the reader. They never reach the servo.
 const worst=layouts.flatMap((r,i)=>r.feedback.filter(f=>f.gained).map(f=>({i,f,error:Math.max(...f.recovered_xyz_mm)}))).sort((a,b)=>b.error-a.error)[0]
 $('worst').disabled=!worst
 $('worst').onclick=()=>{
   change(worst.i,worst.f.stroke+1)
   $('sample').value=samples.indexOf(worst.f)
   plot()
 }
 const buttons=document.querySelectorAll('[data-film]')
 function film(k){
   const m=$('movie'),stem='v132-'+k+'-pair'
   for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.film===k))
   m.pause()
   m.poster=stem+'.png'
   m.src=stem+'.mp4'
   $('direct').href=m.src
   const {i,push}=films[k],r=layouts[i]
   const type=['action','regression','vision'].includes(k)?'Recorded-state replay':'V132 studio capture with both measured traces'
   text('filmNote',title(r)+' · '+type+'. '+r.arms.map((a,j)=>(j?'V132':'V128')+' finished '+mm(a.miss)+' from the goal with '+mm(a.peak)+' peak drift.').join(' '))
   $('toCase').onclick=()=>change(i,push)
   change(i,push)
 }
 for(const b of buttons)b.onclick=()=>film(b.dataset.film)
 const params=new URLSearchParams(location.search),key=params.get('film')
 film(Array.from(buttons).some(b=>b.dataset.film===key)?key:'action')
 const i=layouts.findIndex(r=>r.split+'-'+r.case===params.get('layout'))
 if(i>=0)change(i,/^[0-5]$/.test(params.get('push'))?Number(params.get('push')):5)
 if(params.get('servo')==='worst'&&worst)$('worst').click()
}
startFocus(focus132)
