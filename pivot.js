'use strict'
function startPivot(study){
 const $=id=>document.getElementById(id)
 const text=(id,value)=>{$(id).textContent=value}
 const {layouts,primary,paired,gate,focus,risk,films}=study
 const mm=x=>x.toFixed(2)+' mm'
 const deg=x=>x.toFixed(2)+'°'
 const pct=x=>(100*x).toFixed(2)+'%'
 const ms=x=>x.toFixed(2)+' ms'
 const title=r=>r.split[0].toUpperCase()+r.split.slice(1)+' '+String(r.case).padStart(3,'0')
 const names={full:'V136',v132:'V132',v46:'V46',noactor:'No shifts',noservo:'V132 servo',nospin:'V131 spin',nobudget:'V132 depth'}
 const result=r=>Number(r.arms[0].ok)+2*Number(r.arms[1].ok)
 const labels=['Neither','V132 only','V136 only','Both']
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
 text('compare','V136 passed '+metric(primary.full.wins,layouts.length)+' layouts ('+pct(primary.full.wins/layouts.length)+').')
 text('delta',paired.gained+' gains and '+paired.lost+' regressions. Joint success changed by '+(paired.success.improvement*100).toFixed(2)+' percentage points. The paired 95% interval runs from '+paired.success.ci95.map(x=>(100*x).toFixed(2)).join(' to ')+' points. Exact paired p = '+paired.exact_mcnemar_p.toFixed(3)+'.')
 const current=focus.by_mode.full,previous=focus.by_mode.v132
 const bodies=['Target','Red neighbor','Green neighbor']
 const pre=current.preflight,servo=current.servo
 const raw='https://github.com/LHappyCureall/physical-ai-simulation-lab/'
 text('bodyCount','Each square is one layout. Both policies share a physical first push and the same goal. Compare the positions after each push, or select a square to inspect its camera images.')
 text('coverage','Across '+pre.frames+' V136 approaches, the second camera supplied '+pre.gained+' poses missing overhead, including '+pre.recovered_target+' target poses. All three objects were visible in '+pre.complete_before+' overhead views and '+pre.complete_after+' combined views.')
 text('second','The second planning call took '+ms(previous.calls[1].p95_ms)+' at P95 under V132 and '+ms(current.calls[1].p95_ms)+' under V136. V136 can stop expanding a queue once two feasible strokes keep predicted drift within 18 mm. Image acquisition and registration fall outside this budget.')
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
   ['Issued V134 shifts',study.actor.issued]
 ])
 text('fineCount','V136 changed the prior servo request at '+current.fine.frames+' of '+servo.frames+' feedback instants across '+current.fine.layouts+' layouts. This comparison holds the observed pose and earlier applied request fixed.')
 const rules={qualification:'Pass at least 6 of 12 and match or beat V132',qualification_drift:'No extra qualification breaches',
   qualification_latency:'Qualification P95 below 80 ms',retention:'Match or beat center on four held-out starts',
   joint:'Pass at least 82 of 108 and beat V132',drift:'No extra test breaches',
   latency:'Test P95 below 80 ms',rotation:'At least 30 four-step windows and upper bound below 10°'}
 for(const [k,v] of Object.entries(gate.checks)){
   const r=row('rules',[rules[k],v?'Pass':'Fail'])
   r.cells[1].className=v?'met96':'fail96'
 }
 text('verdict','The deployment rule selects '+names[gate.default]+'. On 12 separate qualification layouts, V136 passed '+gate.qualification.full.successes+' and V132 passed '+gate.qualification.v132.successes+'. The table below uses another 12 layouts shared across five policies.')
 const fourth=risk.all[3],ci=gate.rotation.pooled_ci95
 text('spin',fourth.windows?'V135 averaged '+deg(fourth.current.mean)+' over '+fourth.windows+' complete four-push sequences. The 95% interval runs from '+ci.map(deg).join(' to ')+'. Shorter runs cannot contribute a fourth prediction.':'No complete four-push sequence was available.')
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
   for(const [version,key] of [['v131','earlier'],['v135','current']]){
     const a=sample.risk[version]
     row('risks',[version.toUpperCase(),deg(sample[key].mean),a.predicted.toFixed(2),a.observed])
   }
   const now=sample.risk.v135
   for(const b of now.bins){
     const r=row('bins',[Math.round(b.lower*100)+'–'+Math.round(b.upper*100)+'%',b.n,b.n?pct(b.predicted/b.n):'—',b.n?pct(b.observed/b.n):'—'])
     if(b.observed>b.predicted)r.className='alert132'
   }
   text('riskText','Tinted rows show underestimation. The V135 Brier score is '+now.brier.toFixed(4)+'. Small bins give noisy frequency estimates.')
 }
 $('group').onchange=$('horizon').onchange=riskTable
 riskTable()

 let selected=-1,step=2,views=[],samples=[],channel='rgb',serial=0
 const active=()=>layouts[selected]
 const cache={}
 window.pivotFrames={}
 function frames(family){
   if(!cache[family])cache[family]=new Promise((resolve,reject)=>{
     const js=document.createElement('script')
     js.src='pivot-'+family+'.js'
     js.onload=()=>resolve(window.pivotFrames[family])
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
   const path='reference/pivot/paired/'+r.split+'/full-'+String(r.case).padStart(3,'0')
   $('raw').href=raw+'blob/main/'+path+'.json'
   $('rawView').href=raw+'blob/main/'+path+'.npz'
   $('linkTrial').href='?layout='+r.split+'-'+r.case+'&push='+k+'#trials'
   const details=k===0?'Initial positions.':k===1?'Both arms share the recorded probe.':q?
      'V136 evaluated '+q.tested+' candidates and verified '+q.verified+'. '+(q.issued&&q.issued.length?'The command targeted the '+bodies[q.body].toLowerCase()+'.':'No push issued.')+
      (k===3?' Generated '+q.added+' lateral alternatives. '+q.reviewed+' reached physical review. '+(q.taken?'One was issued.':'No generated command was issued.'):''):'V136 has no search at this step.'
   const time=r.arms.map((a,j)=>(j?'V136':'V132')+' '+(a.ms[k-1]===undefined?'—':ms(a.ms[k-1]))).join(' · ')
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
   text('sampleRisk',title(r)+' · '+(e?'After '+(k-1)+' post-probe pushes, V135 predicted '+pct(e.tail_prob)+' risk. Its actual angular error was '+deg(e.rotation_after_deg)+' versus '+deg(e.rotation_reference_deg)+' for V131.':'Select a completed post-probe push in the layout explorer to see its error.'))
 }
 pairedGrid({layouts,title,result,labels,colors,totals,change})
 $('trial').onchange=()=>change(Number($('trial').value),step)
 $('stroke').oninput=()=>change(selected,Number($('stroke').value))
 $('back').onclick=()=>change(selected,Math.max(0,step-1))
 $('forward').onclick=()=>change(selected,Math.min(5,step+1))
 const filters=[
   ...labels.map((label,i)=>[label,r=>result(r)===i?5:null]),
   ['Slow second call',r=>r.arms[1].ms[1]>=80?2:null],
   ['Third-push alternatives',r=>r.search[3]?.added?3:null],
   ['Issued shift',r=>r.search[3]?.taken?3:null],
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
 // Keep historical interventions separate from the independent paired trials.
 const {forks,actor,refresh}=study
 const filmed=forks.findIndex(r=>r.film)
 const offsets=['Right  −4 mm','Original  0 mm','Left  +4 mm']
 const ink=['#ffca72','#c8b8ff','#65efcc']
 for(const [i,name] of offsets.entries()){
   const pass=forks.filter(r=>r.tracks[i].ok)
   const loss=forks.filter(r=>r.tracks[1].ok&&!r.tracks[i].ok)
   row('forkResults',[name,pass.length,i===1?'—':pass.filter(r=>!r.tracks[1].ok).length,i===1?'—':loss.length])
   const panel=document.createElement('figure')
   panel.innerHTML='<strong style="color:'+ink[i]+'">'+name+'</strong><svg id="path'+i+'" viewBox="0 0 320 206" role="img" aria-label="'+name+' target path"></svg><figcaption id="score'+i+'"></figcaption>'
   $('paths').append(panel)
 }
 for(const [i,r] of forks.entries())$('fork').add(new Option(title(r)+(r.withheld?' · held out':''),i))
 list('proposals',[
   ['Third searches with additions',metric(actor.actor_queries,actor.third_searches)],
   ['Generated commands',actor.commands],
   ['Reached physics review',actor.verified],
   ['Passed feasibility and clearance',actor.safe],
   ['Actually issued',actor.issued],
   ['Issued on passing trials',actor.issued_passes]
 ])
 text('policyNote','The learned policy ranks alternatives. The planner retains the original commands and checks the new ones under the same limits. Counts after the first row refer to individual commands.')
 for(const s of refresh.by_start||[])row('refresh',['Push '+(s.start_push-1),6-s.start_push,deg(s.mean_deg),metric(s.below_ten,refresh.layouts)])
 text('refreshNote','For '+refresh.layouts+' complete sequences, each row predicts the same final orientation from a different recorded observation. Only the first row tests four steps without another image.')
 function scrub(){
   const r=forks[Number($('fork').value)],tick=Number($('tick').value)
   text('elapsed',(tick/240).toFixed(2)+' s')
   const paths=r.tracks.flatMap(t=>t.path)
   const x=paths.map(p=>p[1]),y=paths.map(p=>p[2])
   const x0=Math.min(-14,...x),x1=Math.max(14,...x),y0=Math.min(-14,...y),y1=Math.max(14,...y)
   const scale=Math.min(282/(x1-x0),156/(y1-y0))
   const X=d=>+(160+(d-(x1+x0)/2)*scale).toFixed(2),Y=d=>+(96-(d-(y1+y0)/2)*scale).toFixed(2)
   for(const [i,t] of r.tracks.entries()){
     const pts=t.path.filter(v=>v[0]<=tick)
     const [at,px,py,distance,peak]=pts.at(-1)
     const end=at===t.stop.at(-1)
     const path=pts.map(v=>X(v[1])+','+Y(v[2])).join(' ')
     const c=ink[i]
     $('path'+i).innerHTML='<circle cx="'+X(0)+'" cy="'+Y(0)+'" r="'+10*scale+'" stroke="#f2f6ff" stroke-dasharray="4 3" fill="#ffffff0c"/>'+
       '<path d="M'+X(0)+' '+Y(0)+'h5h-10h5v5v-10" stroke="white"/>'+
       '<polyline points="'+path+'" fill="none" stroke="'+c+'" stroke-width="2.75"/>'+
       '<circle cx="'+X(pts[0][1])+'" cy="'+Y(pts[0][2])+'" r="5" fill="#142a41" stroke="'+c+'" stroke-width="2"/>'+
       '<circle cx="'+X(px)+'" cy="'+Y(py)+'" r="5" fill="'+c+'"/>'+
       '<path d="M16 188h'+10*scale+'" stroke="white" stroke-width="2"/><text x="'+(24+10*scale)+'" y="192" fill="#d8e2f3" font-size="12">10 mm</text>'
     const status=end?(t.ok?'Final · Pass':'Final · Fail'):'Push '+(3+t.stop.filter(v=>v<at).length)
     text('score'+i,status+'\nGoal '+mm(distance)+'   Drift\u00a0'+mm(peak).replace(' ','\u00a0'))
   }
 }
 function loadFork(i){
   const r=forks[i]
   $('fork').value=i
   $('tick').max=Math.max(...r.tracks.map(t=>t.stop.at(-1)))
   $('tick').value=$('tick').max
   $('permalink').href='?fork='+r.split+'-'+r.case+'#branches'
   text('response',title(r)+' · '+(r.withheld?'Held out of fitting':'Training example')+'. By the end of push three, each millimeter of leftward endpoint shift moved the target '+Math.abs(r.gain).toFixed(3)+' mm '+(r.gain<0?'right':'left')+' on average. The fitted slope was '+r.estimate.toFixed(3)+' mm/mm. Peak drift before branching was '+mm(r.prefix)+'.')
   scrub()
 }
 $('fork').onchange=()=>loadFork(Number($('fork').value))
 $('tick').oninput=scrub
 $('rescue').onclick=()=>loadFork(filmed)
 $('harm').onclick=()=>{
   const start=Number($('fork').value)
   for(let j=1;j<=forks.length;j++){
     const i=(start+j)%forks.length,t=forks[i].tracks
     if(t[1].ok&&(!t[0].ok||!t[2].ok)){loadFork(i);break}
   }
 }
 $('third').onclick=()=>{$('tick').value=Math.max(...forks[Number($('fork').value)].tracks.map(t=>t.stop[0]));scrub()}
 $('restore').onclick=()=>{$('tick').value=0;scrub()}
 $('finish').onclick=()=>{$('tick').value=$('tick').max;scrub()}
 loadFork(filmed)

 const dispatch=study.dispatch
 for(const [i,d] of dispatch.entries())$('issued').add(new Option(title(d)+(d.breach===null?'':' · over limit'),i))
 function drift(i){
   const d=dispatch[i],n=d.curve.length-1
   $('issued').value=i
   const X=t=>+(40+423*(t-d.start)/n).toFixed(2),Y=v=>+(191-v*5.6).toFixed(2)
   let plot='<g font-size="12" fill="#46566b"><rect x="'+X(d.push)+'" y="18" width="'+(X(d.lift)-X(d.push))+'" height="173" fill="#e2ebfb"/>'
   for(const k of [0,10,20,30])plot+='<path d="M40 '+Y(k)+'h423" stroke="'+(k===20?'#cc351b':'#bfcee2')+'"/><text x="10" y="'+(Y(k)+4)+'">'+k+'</text>'
   for(const [v,label] of [[d.start,'0 s'],[d.push,'Push'],[d.lift,'Lift'],[d.start+n,(n/240).toFixed(2)+' s']])plot+='<text x="'+X(v)+'" y="213" text-anchor="middle">'+label+'</text>'
   const pts=d.curve.map((v,j)=>X(d.start+j)+','+Y(v)).join(' ')
   plot+='<path d="M40 '+Y(d.plan)+'h423" stroke="#2549e5" stroke-dasharray="5 3" stroke-width="2"/><polyline points="'+pts+'" stroke="#122141" stroke-width="2.5" fill="none"/>'
   if(d.tick>=d.start)plot+='<circle cx="'+X(d.tick)+'" cy="'+Y(d.peak)+'" r="5" fill="'+(d.breach===null?'#06745e':'#cc351b')+'"/>'
   $('history').innerHTML=plot+'<text x="8" y="11">mm</text></g>'
   text('issuedName',title(d)+' · '+Math.abs(d.left)+' mm '+(d.left>0?'left':'right'))
   list('comparePeak',[['Peak through push 2',mm(d.prior)],['Predicted peak',mm(d.plan)],['Measured through push 3',mm(d.peak)],['First breach',d.breach===null?'None':'Tick '+d.breach],['Peak tick',d.tick]])
   text('driftNote','Lift began at tick '+d.lift+'. '+(d.breach!==null?'The risk estimate missed the crossing. ':'The measured drift stayed below the limit. ')+'This compares prediction with execution of one issued command. Other commands in this state were never executed.')
   $('toPush').onclick=()=>change(layouts.findIndex(r=>r.split===d.split&&r.case===d.case),3)
   $('nextIssue').href='?issued='+d.split+'-'+d.case+'#drift'
 }
 $('issued').onchange=()=>drift(Number($('issued').value))
 const issue=new URLSearchParams(location.search).get('issued')||'high-0'
 drift(Math.max(0,dispatch.findIndex(r=>r.split+'-'+r.case===issue)))
 const buttons=document.querySelectorAll('[data-film]')
 function film(k){
   const m=$('movie'),stem='v136-'+k+'-pair'
   for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.film===k))
   m.pause()
   m.poster=stem+'.png'
   m.src=stem+'.mp4'
   $('direct').href=m.src
   const link=$('toCase')
   link.href=k==='branch'?'#branches':'#trials'
   link.textContent=k==='branch'?'Inspect three branches ↓':'Inspect the trial ↓'
   if(k==='branch'){
     text('filmNote',title(forks[filmed])+' · Development replay in Isaac Sim. The left shift brought the target within 10 mm. Each view uses recorded joints and object poses.')
     link.onclick=()=>loadFork(filmed)
     if(selected<0)change(films.action.i,films.action.push)
     return
   }
   const {i,push}=films[k],r=layouts[i]
   const type=['action','regression'].includes(k)?'Recorded-state replay':'V136 studio capture with both measured traces'
   text('filmNote',title(r)+' · '+type+'. '+r.arms.map((a,j)=>(j?'V136':'V132')+' finished '+mm(a.miss)+' from the goal with '+mm(a.peak)+' peak drift.').join(' '))
   $('toCase').onclick=()=>change(i,push)
   change(i,push)
 }
 for(const b of buttons)b.onclick=()=>film(b.dataset.film)
 const params=new URLSearchParams(location.search),key=params.get('film')
 film(Array.from(buttons).some(b=>b.dataset.film===key)?key:'branch')
 const fork=forks.findIndex(r=>r.split+'-'+r.case===params.get('fork'))
 if(fork>=0)loadFork(fork)
 const i=layouts.findIndex(r=>r.split+'-'+r.case===params.get('layout'))
 if(i>=0)change(i,/^[0-5]$/.test(params.get('push'))?Number(params.get('push')):5)
 if(params.get('servo')==='worst'&&worst)$('worst').click()
}
startPivot(pivot136)
