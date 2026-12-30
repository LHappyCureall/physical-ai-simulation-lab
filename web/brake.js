'use strict'
function startPhase(study){
 const $=id=>document.getElementById(id)
 const text=(id,value)=>{$(id).textContent=value}
 const {layouts,primary,paired,gate,focus,risk,films}=study
 const mm=x=>x.toFixed(2)+' mm'
 const deg=x=>x.toFixed(2)+'°'
 const pct=x=>(100*x).toFixed(2)+'%'
 const ms=x=>x.toFixed(2)+' ms'
 const title=r=>r.split[0].toUpperCase()+r.split.slice(1)+' '+String(r.case).padStart(3,'0')
 const names={full:'V144',v140:'V140',v46:'V46',nobrake:'No brake',norl:'V138 price',nospin:'V139 spin',norecover:'No recovery'}
 const result=r=>Number(r.arms[0].ok)+2*Number(r.arms[1].ok)
 const labels=['Neither','V140 only','V144 only','Both']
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
 text('compare','V144 passed '+metric(primary.full.wins,layouts.length)+' layouts ('+pct(primary.full.wins/layouts.length)+').')
 text('delta',paired.gained+' gains and '+paired.lost+' regressions. Joint success changed by '+(paired.success.improvement*100).toFixed(2)+' percentage points. The paired 95% interval runs from '+paired.success.ci95.map(x=>(100*x).toFixed(2)).join(' to ')+' points. Exact paired p = '+paired.exact_mcnemar_p.toFixed(3)+'.')
 const current=focus.by_mode.full,previous=focus.by_mode.v140
 const bodies=['Target','Red neighbor','Green neighbor']
 const pre=current.preflight,servo=current.servo
 const raw='https://github.com/LHappyCureall/physical-ai-simulation-lab/'
 text('bodyCount','Each square is one layout. Both policies share a physical first push and the same goal. Compare the positions after each push, or select a square to inspect its camera images.')
 text('coverage','Across '+pre.frames+' V144 approaches, the second camera supplied '+pre.gained+' poses missing overhead, including '+pre.recovered_target+' target poses. All three objects were visible in '+pre.complete_before+' overhead views and '+pre.complete_after+' combined views.')
 text('second','The second planning call took '+ms(previous.calls[1].p95_ms)+' at P95 under V140 and '+ms(current.calls[1].p95_ms)+' under V144. V144 keeps searching unless a two-push route predicts at least 60% hit probability, at most 15 mm of drift and a nominal miss within 9 mm. Image acquisition and registration fall outside this budget.')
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
   ['Strokes with phase predictions',study.phase.selected]
 ])
 text('fineCount','V134 lateral steering changed the prior request at '+current.fine.frames+' of '+servo.frames+' feedback instants across '+current.fine.layouts+' layouts. This comparison holds the observed pose and earlier applied request fixed.')
 const rules={qualification:'Pass at least 6 of 12 and match or beat V140',qualification_drift:'No extra qualification breaches',
   qualification_latency:'Qualification P95 below 80 ms',retention:'Retain branch policy and critic accuracy',
   joint:'Pass at least 82 of 108 and beat V140',drift:'No extra test breaches',
   latency:'Test P95 below 80 ms',rotation:'At least 30 four-step windows and upper bound below 10°'}
 for(const [k,v] of Object.entries(gate.checks)){
   const r=row('rules',[rules[k],v?'Pass':'Fail'])
   r.cells[1].className=v?'met96':'fail96'
 }
 text('verdict','The deployment rule selects '+names[gate.default]+'. On 12 separate qualification layouts, V144 passed '+gate.qualification.full.successes+' and V140 passed '+gate.qualification.v140.successes+'. The table below uses another 12 layouts shared across five policies.')
 const fourth=risk.all[3],ci=gate.rotation.pooled_ci95
 text('spin',fourth.windows?'V142 averaged '+deg(fourth.current.mean)+' over '+fourth.windows+' complete four-push sequences. The 95% interval runs from '+ci.map(deg).join(' to ')+'. Shorter runs cannot contribute a fourth prediction.':'No complete four-push sequence was available.')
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
   for(const [version,key] of [['v139','earlier'],['v142','current']]){
     const a=sample.risk[version]
     row('risks',[version.toUpperCase(),deg(sample[key].mean),a.predicted.toFixed(2),a.observed])
   }
   const now=sample.risk.v142
   for(const b of now.bins){
     const r=row('bins',[Math.round(b.lower*100)+'–'+Math.round(b.upper*100)+'%',b.n,b.n?pct(b.predicted/b.n):'—',b.n?pct(b.observed/b.n):'—'])
     if(b.observed>b.predicted)r.className='alert132'
   }
   text('riskText','Tinted rows show underestimation. The V142 Brier score is '+now.brier.toFixed(4)+'. Small bins give noisy frequency estimates.')
 }
 $('group').onchange=$('horizon').onchange=riskTable
 riskTable()

 let selected=-1,step=2,views=[],samples=[],channel='rgb',serial=0
 const active=()=>layouts[selected]
 const cache={}
 window.brakeFrames={}
 function frames(family){
   if(!cache[family])cache[family]=new Promise((resolve,reject)=>{
     const js=document.createElement('script')
     js.src='brake-'+family+'.js'
     js.onload=()=>resolve(window.brakeFrames[family])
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
   const path='reference/brake/paired/'+r.split+'/full-'+String(r.case).padStart(3,'0')
   $('raw').href=raw+'blob/main/'+path+'.json'
   $('rawView').href=raw+'blob/main/'+path+'.npz'
   $('linkTrial').href='?layout='+r.split+'-'+r.case+'&push='+k+'#trials'
   const details=k===0?'Initial positions.':k===1?'Both arms share the recorded probe.':q?
      'V144 evaluated '+q.tested+' candidates and verified '+q.verified+'. '+(q.issued&&q.issued.length?'The command targeted the '+bodies[q.body].toLowerCase()+'.':'No push issued.')+
      (k===3?' Generated '+q.added+' lateral alternatives. '+q.reviewed+' reached physical review. '+(q.taken?'One was issued.':'No generated command was issued.'):''):'V144 has no search at this step.'
   const time=r.arms.map((a,j)=>(j?'V144':'V140')+' '+(a.ms[k-1]===undefined?'—':ms(a.ms[k-1]))).join(' · ')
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
   text('sampleRisk',title(r)+' · '+(e?'After '+(k-1)+' post-probe pushes, V142 predicted '+pct(e.tail_prob)+' risk. Its actual angular error was '+deg(e.rotation_after_deg)+' versus '+deg(e.rotation_reference_deg)+' for V139.':'Select a completed post-probe push in the layout explorer to see its error.'))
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
 const {phase:stats,refresh}=study
 for(const s of refresh.by_start||[])row('refresh',['Push '+(s.start_push-1),6-s.start_push,deg(s.mean_deg),metric(s.below_ten,refresh.layouts)])
 text('refreshNote','For '+refresh.layouts+' complete sequences, each row predicts the same final orientation from a different recorded observation. Only the first row tests four steps without another image.')
 const issued=layouts.flatMap((r,i)=>r.traces.map(d=>({i,d})))
 const stages=['Approach','Push','Lift','Settle']
 const times=['⅓ push','⅔ push','Push end','Lift end','Settled']
 const ref=({i,d})=>layouts[i].split+'-'+layouts[i].case+'-'+d.push
 const peak=({d})=>Math.max(...d.actual)
 const under=t=>peak(t)-Math.max(...t.d.forecast)
 const most=issued.reduce((ix,t,k)=>under(t)>under(issued[ix])?k:ix,0)
 const name=({i,d})=>title(layouts[i])+' · Push '+d.push
 for(const [k,t] of issued.entries())$('issued').add(new Option(name(t)+(peak(t)>20?' · >20 mm':''),k))
 text('driftIntro','Franka executed '+stats.selected+' strokes after the shared probes. In '+stats.observed+' of them a neighbor was more than 20 mm from its starting point. Compare each forecast with the recorded path from approach to settling.')
 list('allStages',[
   ...stages.map(s=>[s+' peak MAE',mm(stats[s.toLowerCase()+'_mae_mm'])]),
   ['Breach forecasts / observed',stats.expected.toFixed(2)+' / '+stats.observed],
   ['Brier score',stats.brier.toFixed(4)]
 ])
 list('changes',[
   ['Menus with forecasts',stats.reviews],
   ['Reviewed candidates',stats.candidates],
   ['Risk vetoes',stats.vetoes],
   ['Risk · changed queue / contact',stats.risk_changes+' / '+stats.risk_contacts],
   ['Return · changed queue / contact',stats.rl_changes+' / '+stats.rl_contacts]
 ])
 const ink='#d9e5f5',mint='#6ff0ce',orange='#ffb099',blue='#80b1ff',gridColor='#36516b'
 const label=(x,y,value,color=ink,align='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" fill="'+color+'" font-size="13">'+value+'</text>'
 const line=(x,y,x2,y2,color,width=1,dash='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+x2+'" y2="'+y2+'" stroke="'+color+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'"/>'
 const circle=(x,y,color,fill,r=5)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" stroke="'+color+'" stroke-width="2" fill="'+fill+'"/>'
 function chart(d,j){
   const limit=Math.max(25,Math.ceil((Math.max(...d.actual,...d.forecast)+2)/5)*5)
   const X=k=>42+444*k/d.cuts.at(-1),Y=n=>238-190*n/limit
   let out=''
   for(const [k,stage] of stages.entries()){
     const x=X(d.cuts[k]),end=X(d.cuts[k+1])
     if(k===1||k===2)out+='<rect x="'+x+'" y="35" width="'+(end-x)+'" height="203" fill="'+(k===1?'#203d59':'#264961')+'"/>'
     out+=line(x,35,x,238,gridColor)
     out+=label((x+end)/2,22,stage)
   }
   for(let n=0;n<=limit;n+=limit<=35?5:10){
     out+=label(32,Y(n)+4,n,n===20?orange:ink,'end')
     out+=line(42,Y(n),486,Y(n),n===20?orange:gridColor,n===20?1.6:1,n===20?'5 4':'')
   }
   for(const [k,v] of d.forecast.entries())out+=line(X(d.cuts[k])+1,Y(v),X(d.cuts[k+1])-1,Y(v),blue,3)
   const pts=d.curve.map(([k,v])=>X(k).toFixed(1)+','+Y(v).toFixed(2))
   out+='<polyline points="'+pts.join(' ')+'" stroke="'+mint+'" fill="none" stroke-width="2.5"/>'
   const tick=d.samples[j],v=d.curve.find(r=>r[0]===tick)[1]
   out+=line(X(tick),34,X(tick),243,ink,1.5,'4 4')+circle(X(tick),Y(v),ink,mint)
   out+=label(42,266,'0 s',ink,'start')+label(265,266,'Tick '+(tick+d.tick)+' · '+mm(v),mint)+label(486,266,(d.cuts.at(-1)/240).toFixed(2)+' s',ink,'end')
   $('history').innerHTML=out
 }
 function mapBodies(d,j){
   const points=[...d.observed.flat(),...d.predicted.flat(),...d.origin]
   const x=points.map(v=>v[0]),y=points.map(v=>v[1])
   const scale=Math.min(410/(Math.max(...x)-Math.min(...x)+22),215/(Math.max(...y)-Math.min(...y)+22))
   const X=v=>255+(v-(Math.max(...x)+Math.min(...x))/2)*scale
   const Y=v=>133-(v-(Math.max(...y)+Math.min(...y))/2)*scale
   let out=''
   for(let i=1;i<=9;i++)out+=line(i*51,0,i*51,246,gridColor)
   for(let i=1;i<=5;i++)out+=line(0,i*48,510,i*48,gridColor)
   for(const [i,c] of ['#ffce57','#ff8878','#6ff0ce'].entries()){
     const [a,b]=d.predicted[j][i],[x,y]=d.observed[j][i]
     const track=[d.origin,...d.observed.slice(0,j+1)].map(list=>X(list[i][0]).toFixed(1)+','+Y(list[i][1]).toFixed(1))
     out+='<polyline points="'+track.join(' ')+'" fill="none" stroke="'+c+'" stroke-width="2.2"/>'
     out+=line(X(a),Y(b),X(x),Y(y),ink,1.4,'3 3')
     out+=circle(X(x),Y(y),c,c,4)+circle(X(a),Y(b),c,'none',8)
     out+=label(85+i*170,270,['Target','Red','Green'][i]+' '+mm(Math.hypot(x-a,y-b)),c)
   }
   out+=line(20,23,20+scale*20,23,ink,2)+label(29+scale*20,28,'20 mm',ink,'start')
   $('contactMap').innerHTML=out
   text('shot',times[j]+' · XY error')
 }
 let moment=3
 const palette=['#80b1ff','#6ff0ce','#ffb099']
 function plotValues(id,lines,threshold,height,marks=[]){
   const xs=lines.flatMap(l=>l.map(a=>a[0]))
   if(!xs.length){$(id).replaceChildren();return}
   const zero=Math.min(...xs),end=Math.max(zero+1,...xs)
   const top=Math.ceil(Math.max(threshold+1,...lines.flatMap(l=>l.map(a=>a[1])))/5)*5
   const x=t=>44+448*(t-zero)/(end-zero),y=v=>height-36-(height-58)*v/top
   const line=(t,b,color,dash)=>'<path d="M44 '+y(t)+' H496" fill="none" stroke="'+color+'" '+(dash?'stroke-dasharray="5 4"':'')+'/>'+
      '<text x="36" y="'+(y(t)+4)+'" fill="'+color+'" text-anchor="end" font-size="12">'+b+'</text>'
   let out=line(top,top,'#acc1d5')+line(0,0,'#acc1d5')+line(threshold,threshold,'#ffb099',true)
   for(const [k,data] of lines.entries()){
     out+='<polyline points="'+data.map(([a,b])=>x(a)+','+y(b)).join(' ')+'" fill="none" stroke="'+palette[k]+'" stroke-width="2.5"/>'
     if(marks.length&&k===0)for(const [a,b] of data)out+='<circle cx="'+x(a)+'" cy="'+y(b)+'" r="3.3" fill="'+palette[k]+'"/>'
   }
   for(const [a,b] of marks)out+='<path d="M'+x(a)+' 11 V'+(height-35)+'" stroke="#fff" stroke-dasharray="3 3"/><circle cx="'+x(a)+'" cy="'+y(b)+'" fill="#fff" r="4"/>'
   for(const t of [zero,end])out+='<text x="'+x(t)+'" y="'+(height-10)+'" fill="white" font-size="13" text-anchor="'+(t===zero?'start':'end')+'">'+((t-zero)/240).toFixed(2)+' s</text>'
   $(id).innerHTML=out
 }
 const br=study.braking
 text('overallBrake','The controller shortened the requested travel in '+br.trimmed_strokes+' pushes across '+br.trimmed_layouts+' layouts. It reconsidered risk on '+br.active+' subsequent calls and changed '+br.changed+' top proposals. A smaller request does not guarantee a shorter physical path.')
 function monitor(t){
   const d=t.d,a=d.alarms,s=$('eventStep')
   const first=a.findIndex(v=>v.trim_mm>1e-6)
   const rec=d.next_call
   text('nextCall',rec?.active?'Next call · '+(rec.changed?'The recovery charge changed the proposal.':'Recovery pricing kept the same proposal.'):rec?'The next plan used the normal risk margin.':'The episode ended after this stroke.')
   s.disabled=!a.length
   s.max=Math.max(0,a.length-1)
   s.value=first>=0?first:Math.max(0,Math.floor(a.length*.7))
   s.oninput=()=>{
     const e=a[Number(s.value)]
     text('alarmTitle',name(t))
     text('eventNow',e?(Number(s.value)+1)+' / '+a.length:'No exposure')
     text('alarmClock',e?'Tick '+(d.tick+d.cuts[1]+e.tick):'—')
     text('eventReadout',e?(e.latched?'Braking · ':'Monitoring · ')+e.visible+' of 2 neighbors visible. Last estimated drift '+mm(e.drift_mm)+', forecast '+mm(e.forecast_mm)+', measured '+mm(e.recorded)+'. Forward travel request reduced by '+mm(e.trim_mm)+'.':'This stroke has no servo samples.')
     const observations=d.curve.filter(([u])=>u>=d.cuts[1]&&u<=d.cuts[3]).map(([u,v])=>[u-d.cuts[1],v])
     plotValues('alarmChart',[a.map(v=>[v.tick,v.forecast_mm]),observations,a.map(v=>[v.tick,v.trim_mm])],20,248,e?[[e.tick,e.recorded]]:[])
   }
   s.oninput()
 }
 const forks=study.forks
 const hasRescue=f=>!f.tests[0].success&&f.tests.some(v=>v.success)
 const lost=f=>f.tests[0].success&&f.tests.some(v=>!v.success)
 for(const [i,f] of forks.entries())$('fork').add(new Option(title(f),i))
 function branch(i){
   const f=forks[i],a=f.tests
   $('fork').value=i
   text('forkStart',title(f)+' · '+(f.index===4?'Held out':'Training'))
   list('forkRows',a.map((v,j)=>[['Original','−10 mm','−20 mm'][j],mm(v.miss_mm),mm(v.peak_mm),v.success?'Pass':'Fail']))
   text('forkEffect',(hasRescue(f)?'Shortening rescued this start. ':lost(f)?'A shorter request lost a pass here. ':'All three branches had the same outcome. ')+
      'Across '+forks.length+' starts, shorter pushes rescued '+forks.filter(hasRescue).length+' and lost at least one pass on '+forks.filter(lost).length+'.')
   for(const [id,k,limit] of [['forkMiss',1,10],['forkDrift',2,20]])
      plotValues(id,a.map(v=>v.curve.map(s=>[s[0],s[k]])),limit,225)
   $('linkFork').href='?fork='+f.split+'-'+f.case+'#forks'
 }
 for(const [id,test] of [['rescue',hasRescue],['negative',lost]]){
   $(id).disabled=!forks.some(test)
   $(id).onclick=()=>{
      for(let n=1;n<=forks.length;n++){
        const k=(Number($('fork').value)+n)%forks.length
        if(test(forks[k])){branch(k);return}
      }
   }
 }
 $('fork').onchange=()=>branch(Number($('fork').value))
 const arg=new URLSearchParams(location.search).get('fork')
 branch(Math.max(0,forks.findIndex(f=>arg?arg===f.split+'-'+f.case:hasRescue(f))))
 function drift(k){
   const t=issued[k],{i,d}=t
   monitor(t)
   $('issued').value=k
   $('nextIssue').href='?contact='+ref(t)+'&moment='+moment+'#drift'
   $('toPush').onclick=()=>change(i,d.push)
   chart(d,moment)
   mapBodies(d,moment)
   for(const b of document.querySelectorAll('[data-time]'))b.setAttribute('aria-pressed',String(Number(b.dataset.time)===moment))
   const verdict=peak(t)>20?'Over the 20 mm limit.':'Within the 20 mm limit for this stroke.'
   text('driftNote',name(t)+' · The forecast peak was '+mm(Math.max(...d.forecast))+'. The measured peak was '+mm(peak(t))+'. '+verdict)
   text('issuedName',name(t)+' · '+bodies[d.body])
   $('comparePeak').replaceChildren()
   for(const [j,s] of stages.entries()){
     const delta=d.actual[j]-d.forecast[j]
     const r=row('comparePeak',[s,d.forecast[j].toFixed(2),d.actual[j].toFixed(2),(delta>0?'+':'')+delta.toFixed(2)])
     if(d.actual[j]>20)r.cells[2].className='high'
   }
   list('proposal',[
     ['Raw → calibrated breach risk',pct(d.raw)+' → '+pct(d.prob)],
     ['Risk through remaining actions',pct(d.future)],
     ['Risk / return charges',mm(d.risk)+' / '+mm(d.rl)],
     ['Momentum reversal forecast',pct(d.reversal)],
     ['High-regime probability',pct(d.high)],['Worst quartile return',d.cvar.toFixed(3)],
     ['Visual update gain',d.visual.toFixed(3)],
     ['Search depth',d.depth]
   ])
 }
 $('issued').onchange=()=>drift(Number($('issued').value))
 for(const b of document.querySelectorAll('[data-time]'))b.onclick=()=>{moment=Number(b.dataset.time);drift(Number($('issued').value))}
 $('worstPeak').onclick=()=>drift(most)
 for(const [id,test] of [['nextBrake',t=>t.d.alarms.some(e=>e.trim_mm>1.e-6)],['nextBreach',t=>peak(t)>20],['nextPolicy',t=>t.d.rl_change||t.d.risk_change]]){
   $(id).disabled=!issued.some(test)
   $(id).onclick=()=>{
     const start=Number($('issued').value)
     for(let j=1;j<=issued.length;j++){
       const i=(start+j)%issued.length
       if(test(issued[i])){drift(i);break}
     }
   }
 }
 drift(most)
 const buttons=document.querySelectorAll('[data-film]')
 function film(k){
   const m=$('movie'),stem='v144-'+k+'-pair'
   for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.film===k))
   m.pause()
   m.poster=stem+'.png'
   m.src=stem+'.mp4'
   $('direct').href=m.src
   const link=$('toCase')
   const {i,push}=films[k],r=layouts[i]
   const index=issued.findIndex(a=>a.i===i&&a.d.push===push)
   link.href=index>=0?'#drift':'#trials'
   link.textContent=index>=0?'Compare forecast with motion ↓':'Inspect this trial ↓'
   if(index>=0)drift(index)
   const type=['action','regression','peak'].includes(k)?'Recorded-state replay':'V144 studio capture with both measured traces'
   text('filmNote',title(r)+' · '+type+'. '+r.arms.map((a,j)=>(j?'V144':'V140')+' finished '+mm(a.miss)+' from the goal with '+mm(a.peak)+' peak drift.').join(' '))
   link.onclick=()=>{if(index>=0)drift(index);change(i,push)}
   change(i,push)
 }
 for(const b of buttons)b.onclick=()=>film(b.dataset.film)
 const params=new URLSearchParams(location.search),key=params.get('film')
 film(Array.from(buttons).some(b=>b.dataset.film===key)?key:'peak')
 const contact=issued.findIndex(t=>ref(t)===params.get('contact'))
 if(contact>=0){
   moment=/^[0-4]$/.test(params.get('moment'))?Number(params.get('moment')):3
   drift(contact)
   change(issued[contact].i,issued[contact].d.push)
 }
 const i=layouts.findIndex(r=>r.split+'-'+r.case===params.get('layout'))
 if(i>=0)change(i,/^[0-5]$/.test(params.get('push'))?Number(params.get('push')):5)
 if(params.get('servo')==='worst'&&worst)$('worst').click()
 const series=refresh.rows
 const gain=t=>t.forecasts_deg[0]-t.forecasts_deg[1]
 const rank=series.slice().sort((a,b)=>gain(b)-gain(a))
 for(const t of series)$('sequence').add(new Option(title(t),String(t.index)))
 function refreshCase(t){
   $('sequence').value=t.index
   text('sequenceName',title(t)+' · V142 endpoint error')
   list('revised',t.forecasts_deg.map((v,j)=>['Push '+(j+1),4-j,deg(v)]))
   text('refreshEffect',title(t)+' · The first update '+(gain(t)>0?'reduced':'increased')+' the error by '+deg(Math.abs(gain(t)))+'. It helped in '+metric(series.filter(s=>gain(s)>0).length,series.length)+' layouts.')
   $('firstUpdate').onclick=()=>change(t.index,3)
   $('linkSequence').href='?layout='+t.split+'-'+t.case+'&push=5#updates'
 }
 $('sequence').onchange=()=>refreshCase(series.find(t=>t.index===Number($('sequence').value)))
 $('maxGain').onclick=()=>refreshCase(rank[0])
 $('maxLoss').onclick=()=>refreshCase(rank[rank.length-1])
 refreshCase(series.find(t=>t.index===i)||rank[0])
}
startPhase(brake144)
