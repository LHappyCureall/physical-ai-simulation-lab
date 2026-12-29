'use strict'
function startDescent(study){
 const $=id=>document.getElementById(id)
 const text=(id,value)=>{$(id).textContent=value}
 const {layouts,primary,paired,gate,descent,spin,branches,incident:h,recovery,films}=study
 const mm=x=>x.toFixed(2)+' mm'
 const deg=x=>x.toFixed(2)+'°'
 const pct=x=>(100*x).toFixed(2)+'%'
 const ms=x=>x.toFixed(2)+' ms'
 const title=r=>r.split[0].toUpperCase()+r.split.slice(1)+' '+String(r.case).padStart(3,'0')
 const names={full:'V128',v124:'V124',v46:'V46',nosweep:'No sweep',novision:'No camera check',notip:'No tilt',nolearn:'No update',nospin:'V123 spin'}
 const result=r=>Number(r.arms[0].ok)+2*Number(r.arms[1].ok)
 const labels=['Neither','V124 only','V128 only','Both']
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
 text('compare','V128 passed '+metric(primary.full.wins,layouts.length)+' layouts ('+pct(primary.full.wins/layouts.length)+').')
 text('delta',paired.gained+' gains and '+paired.lost+' regressions. Joint success changed by '+(paired.success.improvement*100).toFixed(2)+' percentage points. The paired 95% interval runs from '+paired.success.ci95.map(x=>(100*x).toFixed(2)).join(' to ')+'. Exact paired p = '+paired.exact_mcnemar_p.toFixed(3)+'.')
 text('bodyCount','The new review checked '+descent.candidates+' physically feasible queues and blocked '+descent.blocked+'. The camera checked '+descent.preflight+' approaches. Franka withdrew '+descent.retreats+' times and executed '+descent.replanned+' replacements.')
 text('viewNote','All three poses were visible in '+metric(descent.all_visible,descent.preflight)+' frames. A missing pose raises the clearance requirement from 2 to 4 mm for that body. All four withdrawals used the previous poses and new joint readings because none of the three poses could be refreshed.')
 text('spinSummary','With the same '+spin.windows+' complete sequences, mean target error was '+deg(spin.rotation_deg.before)+' for V123 and '+deg(spin.rotation_deg.after)+' for V127. Its 95% interval spans '+spin.rotation_deg.after_ci95.map(deg).join(' to ')+'.')
 const checks={qualification:'Qualification passes',qualification_drift:'Qualification drift',qualification_latency:'Qualification P95',retention:'Learning retention',joint:'Joint success >75%',drift:'No added drift breaches',latency:'Planning P95 <80 ms',rotation:'Stable four-step error <10°'}
 for(const [k,v] of Object.entries(gate.checks)){
  row('rules',[checks[k],v?'Pass':'Hold']).lastElementChild.className=v?'met96':'fail96'
 }
 text('verdict',names[gate.default]+' is the selected policy. On 12 separate qualification layouts V124 passed '+gate.qualification.v124.successes+' and V128 passed '+gate.qualification.full.successes+'. Promotion requires every check, including at least 82 joint successes and 30 complete rotation sequences with a 95% upper bound under 10°.')
 const bumps=recovery.checks
 text('practiceNote','Franka first approached candidate '+(recovery.original+1)+'. Normal planning would have chosen candidate '+(recovery.unforced+1)+'. '+(recovery.selected==null?'It stopped.':'It executed candidate '+(recovery.selected+1)+'.')+' Final target error was '+mm(recovery.miss_mm)+'. Neighbor drift reached '+mm(recovery.peak_in_suffix_mm)+' in the recorded segment.')
 for(const [i,c] of bumps.entries())row('practiceRows',[i+1,mm(Math.min(...c.gap_mm)),c.rise_mm==null?'—':mm(c.rise_mm),c.retreat?'Withdraw':'Proceed'])

 // Orthographic scene from the measured XYZW pose. Units are mm about the initial red center.
 const lerp=(a,b,t)=>a.map((x,i)=>x+t*(b[i]-x))
 const reference=h.observed[1].slice(0,3)
 const local=p=>reference.map((x,i)=>1000*(p[i]-x))
 const corners=[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]]
 const faces=[[0,3,2,1],[4,5,6,7],[0,1,5,4],[2,3,7,6],[0,4,7,3],[1,2,6,5]]
 const palette=[['#8c3541','#ff927e','#d3484a','#ce5345','#aa4044','#fb745e'],
                ['#728cae','#ffffff','#c3d7e5','#b1cfeb','#90adca','#ddefff']]
 function rotate([x,y,z],q){
   const [a,b,c,w]=q
   const u=2*(b*z-c*y),v=2*(c*x-a*z),l=2*(a*y-b*x)
   return [x+w*u+b*l-c*v,y+w*v+c*u-a*l,z+w*l+a*v-b*u]
 }
 const line=(pts,tint,width=2,dash='')=>'<polyline points="'+pts.map(p=>p.slice(0,2).join(',')).join(' ')+'" fill="none" stroke="'+tint+'" stroke-width="'+width+'" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="'+dash+'"/>'
 function scene(){
   const tick=Number($('tick').value),az=Number($('azimuth').value),a=az*Math.PI/180
   const ca=Math.cos(a),sa=Math.sin(a)
   const projection=([x,y,z])=>{
     x-=8
     const u=x*ca-y*sa,v=x*sa+y*ca
     return [330+3.0*u,274-3.0*(.47*v+.883*z),-.883*v+.47*z]
   }
   const pieces=[]
   function box(center,q,offset,size,tone){
     const pts=corners.map(c=>projection(rotate(c.map((v,i)=>v*size[i]+offset[i]),q).map((v,i)=>v+center[i])))
     for(const [j,ids] of faces.entries()){
       const p=ids.map(i=>pts[i]),[a,b,c]=p
       if((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])>=0)continue
       pieces.push([p.reduce((s,v)=>s+v[2],0)/4,'<polygon stroke="#25364c" stroke-width=".95" fill="'+palette[tone][j]+'" points="'+p.map(v=>v.slice(0,2).join(',')).join(' ')+'"/>'])
     }
   }
   let svg=''
   for(let j=-140;j<=140;j+=20){
     svg+=line([[-150,j,-16],[150,j,-16]].map(projection),'#16344f',1)
     svg+=line([[j,-150,-16],[j,150,-16]].map(projection),'#16344f',1)
   }
   const red=h.red[tick]
   for(const [x,y] of h.cells[1])box(local(red),red.slice(3),[1000*x,1000*y,0],[13,13,16],0)
   box(local(h.tcp[tick]),[0,0,0,1],[0,0,0],[12,26,7],1)
   svg+=pieces.sort((a,b)=>a[0]-b[0]).map(x=>x[1]).join('')
   const vertical=[.200,.116].map(z=>projection(local([...h.command_xy,z])))
   svg+=line(vertical,'#ffcd64',2.2,'5 5')
   const path=h.path.map(p=>projection(local(p)))
   svg+=line(path,'#60f5d7',2.7)
   const j=h.knots.findIndex(k=>k>=tick),pred=j===0?path[0]:lerp(path[j-1],path[j],(tick-h.knots[j-1])/(h.knots[j]-h.knots[j-1]))
   const actual=projection(local(h.tcp[tick]))
   for(const [p,c,r] of [[pred,'#58f0d2',6],[actual,'#ffffff',3]]){
     svg+='<circle cx="'+p[0]+'" cy="'+p[1]+'" r="'+r+'" fill="'+c+'" stroke="#10233b" stroke-width="1.5"/>'
   }
   $('iso').innerHTML=svg
   $('degrees').value=az+'°'
   $('at').value=h.start+tick
   const dt=Math.round(1000*(tick-h.advance)/h.clock_hz)
   text('time',dt?Math.abs(dt)+' ms before push':'Push begins')
   text('moment',!dt?'Horizontal push begins':tick>=h.tip?'Neighbor tipped':tick>=h.contact?'Hand impulse detected':tick===h.check?'V128 review point':'Descending')
   list('sample',[['Paddle X deviation',mm(1000*(h.tcp[tick][0]-h.command_xy[0]))],['Neighbor drift',mm(h.drift[tick])],['Neighbor tilt',deg(h.angle[tick])]])
   for(const b of document.querySelectorAll('[data-jump]'))b.setAttribute('aria-pressed',String(h[b.dataset.jump]===tick))
 }
 $('tick').value=h.contact
 $('tick').oninput=$('azimuth').oninput=scene
 for(const b of document.querySelectorAll('[data-jump]'))b.onclick=()=>{$('tick').value=h[b.dataset.jump];scene()}
 text('risk','The V127 reconstruction gave a '+pct(h.forecast.p45)+' chance of reaching 45° tilt. Either the 35% risk limit or the predicted overlap would block this queue.')
 scene()

 const scan=study.boundary.rows,summary=study.boundary.summary
 text('sensitivity','At 1.2 mm the vertical model flagged '+metric(summary.vertical.tp,summary.contacts)+' contacts. The swept path flagged '+summary.swept.tp+' with '+summary.swept.fp+' extra alerts.')
 function sensitivity(){
   const index=Number($('offset').value)+6,shot=scan[index]
   const x=i=>54+24*i,y=mm=>175-8*mm
   let plot=''
   for(const g of [-10,-5,0,5,10,15,20]){
     plot+='<text x="39" y="'+(y(g)+4)+'" text-anchor="end">'+g+'</text>'
     plot+=line([[48,y(g)],[542,y(g)]],g?'#1c3951':'#8eacc7',1)
   }
   plot+=line([[48,y(1.2)],[542,y(1.2)]],'#c2d9ef',1,'5 5')
   plot+=line([[x(index),8],[x(index),267]],'#ffffff',1.8)
   for(const [field,color] of [['vertical_mm','#ffcd64'],['swept_mm','#58f0d2']]){
     plot+=line(scan.map((q,i)=>[x(i),y(q[field])]),color,2.5)
     for(const [i,r] of scan.entries())plot+='<circle fill="'+color+'" cx="'+x(i)+'" cy="'+y(r[field])+'" r="'+(i===index?5.5:3.1)+'"/>'
   }
   for(const [i,r] of scan.entries()){
     plot+='<rect x="'+(x(i)-9)+'" y="262" width="18" height="8" rx="2" fill="'+(r.contact?'#ff907b':'#2a4b68')+'"/>'
     if(i%2===0)plot+='<text x="'+x(i)+'" y="288" text-anchor="middle">'+r.offset+'</text>'
   }
   $('scan').innerHTML=plot
   text('distance',(shot.offset>0?'+':'')+shot.offset+' mm')
   text('touch',shot.contact?'Contact at descent tick '+shot.tick:'No contact on descent')
   list('impact',[['Vertical clearance',mm(shot.vertical_mm)],['Swept clearance',mm(shot.swept_mm)],['Geometry rule',shot.swept_mm<study.boundary.margin_mm?'Block':'Allow'],['Hand impulse',shot.hand_Ns.toFixed(4)+' N·s'],['Maximum tilt',deg(shot.tilt_deg)],['Peak neighbor drift',mm(shot.drift_mm)]])
 }
 $('offset').oninput=sensitivity
 $('scan').onclick=e=>{
   const p=new DOMPoint(e.clientX,e.clientY).matrixTransform($('scan').getScreenCTM().inverse())
   $('offset').value=Math.round((p.x-54)/24)-6
   sensitivity()
 }
 sensitivity()
 const shadow=study.shadow,ss=shadow.summary
 text('observed','The baseline executed '+ss.actions+' approaches after the probe across '+ss.layouts+' layouts. We observed '+ss.contacts+' hand contacts during descent. Test both paths on exactly these actions.')
 text('tipResult',ss.tilts?'At its fixed '+pct(shadow.veto)+' cutoff, the tilt veto flagged '+metric(ss.tilt.tp,ss.tilts)+' strokes reaching 45° and raised '+ss.tilt.fp+' other alerts.':'No body reached 45° in these strokes. The tilt veto raised '+ss.tilt.fp+' false alerts. We cannot estimate how often it catches real tips from this sample.')
 function recount(){
   const g=Number($('gap').value)
   $('millimeters').value=g.toFixed(1)+' mm'
   $('recount').replaceChildren()
   for(const [name,key] of [['Vertical','vertical_mm'],['Tracked','swept_mm']]){
     const blocked=shadow.rows.filter(r=>r[key]<g),hits=blocked.filter(r=>r.contact).length
     row('recount',[name,hits,ss.contacts-hits,blocked.length-hits])
     if(key==='swept_mm')text('trade','The tracked path would block '+metric(blocked.length,ss.actions)+' approaches. False alerts on clear descents total '+(blocked.length-hits)+'.')
   }
 }
 $('gap').oninput=recount
 $('resetGap').onclick=()=>{$('gap').value=shadow.margin_mm;recount()}
 $('resetGap').click()

 const current=()=>layouts[$('trial').selectedIndex],step=()=>Number($('stroke').value)
 const selected=()=>current().search[step()]
 const bodies=['Target','Red','Green']
 const number=i=>i==null?'stop':'#'+(i+1)
 const canvas=$('camera'),ctx=canvas.getContext('2d')
 let serial=0,depth=null,channel='rgb',ready
 function cameraFrames(){
   if(!ready)ready=new Promise((ok,fail)=>{
     const s=document.createElement('script')
     s.src='descent-frames.js'
     s.onload=()=>ok(camera128)
     s.onerror=fail
     document.head.append(s)
   })
   return ready
 }
 async function exposure(f){
   const id=++serial
   depth=null
   text('range','')
   ctx.clearRect(0,0,640,360)
   $('missing').hidden=false
   text('missing',f?'Loading exposure…':'Select a push with pre-contact feedback.')
   for(const b of document.querySelectorAll('[data-sensor]')){
     b.disabled=!f
     b.setAttribute('aria-pressed',String(b.dataset.sensor===channel))
   }
   text('clock',f?title(current())+' · Tick '+f.tick:'No exposure')
   if(!f)return
   try{
     const [jpeg,bits]=(await cameraFrames())[f.frame]
     if(id!==serial)return
     if(channel==='rgb'){
       const img=new Image()
       img.src='data:image/jpeg;base64,'+jpeg
       await img.decode()
       if(id!==serial)return
       ctx.drawImage(img,0,0)
     }else{
       const data=Uint8Array.from(atob(bits),c=>c.charCodeAt(0))
       const bytes=await new Response(new Blob([data]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer()
       if(id!==serial)return
       if(bytes.byteLength!==640*360*2)throw Error('Unexpected depth shape')
       const m=depth=new Uint16Array(bytes)
       const rgb=ctx.createImageData(640,360)
       for(let i=0;i<m.length;i++){
         // Highlight the 32 mm tiles against the 820 mm background with a nonlinear scale.
         const t=Math.min(1,Math.sqrt(Math.max(0,(820-m[i])/450)))
         rgb.data[4*i]=11+211*t*t
         rgb.data[4*i+1]=30+219*Math.min(1,t*1.55)
         rgb.data[4*i+2]=51+183*Math.min(1,t*1.85)
         rgb.data[4*i+3]=255
       }
       ctx.putImageData(rgb,0,0)
       text('range','Nearer → brighter')
     }
     $('missing').hidden=true
   }catch(err){
     if(id===serial)text('missing','This view could not be decoded. Open the raw trial or use a current browser.')
   }
 }
 canvas.onpointermove=e=>{
   if(!depth)return
   const b=canvas.getBoundingClientRect(),x=Math.min(639,Math.max(0,Math.floor(640*(e.clientX-b.x)/b.width)))
   const y=Math.min(359,Math.max(0,Math.floor(360*(e.clientY-b.y)/b.height)))
   text('range',depth[y*640+x]+' mm')
 }
 function showFrame(){
   const d=selected()?.d,f=d?.checks[$('attempt').selectedIndex]
   $('checked').hidden=!f
   exposure(f)
   $('views').replaceChildren()
   if(!f)return
   for(const [i,g] of f.gap_mm.entries()){
     const r=row('views',[bodies[i],f.visible[i]?'Fresh':'Prior',mm(g),mm(f.limits_mm[i])])
     r.className=g<f.limits_mm[i]?'fail96':''
   }
   const action=f.retreat?'Withdrew '+mm(f.rise)+'. '+(f.next==null?'No replacement.':'Try '+number(f.next)+'.'):'Proceed with '+number(f.index)+'.'
   text('cameraVerdict',action+' Registration took '+ms(f.ms)+'. '+(f.stale?'Measured displacement exceeded 4 mm.':''))
 }
 $('attempt').onchange=showFrame
 for(const b of document.querySelectorAll('[data-sensor]'))b.onclick=()=>{channel=b.dataset.sensor;showFrame()}
 function showCost(){
   const q=selected(),d=q?.d,idx=Number($('candidate').value),r=d?.rows[idx]
   for(const id of ['costs','tipTable','mixture'])$(id).replaceChildren()
   $('candidate').disabled=!r
   $('mixture').hidden=!r
   text('turnNote',r?'The three signed corrections below are relative to the V123 prediction. Bar length shows probability.':'No rotation mixture for this decision.')
   text('alternatives','')
   text('candidateNote','')
   if(!r)return
   const f=q.review[idx]
   const blocked=[r.sweep_block?'clearance':null,r.tip_block?'tilt':null].filter(Boolean)
   const desc=blocked.length?'Blocked by '+blocked.join(' and ')+'.':idx===d.selected?'Executed.':idx===d.proposed?'Proposed and withdrawn.':'Feasible alternative.'
   text('candidateNote',desc+' '+(f.body?'Move a neighbor.':'Push the target.')+' Lower total cost is preferred. Fees are in equivalent millimeters.')
   list('costs',[['Tightest swept gap',mm(Math.min(...r.gap_mm))],['Clearance cost',mm(1000*r.edge_m)],['Tilt cost',mm(1000*r.tip_m)],['Angular cost',mm(1000*r.angular_m)],['Policy update',mm(1000*f.learn_m)],['Total cost',mm(1000*r.total_m)]])
   let svg=''
   for(const [i,v] of r.turns_deg.entries()){
     const y=38+i*51
     svg+='<text x="20" y="'+y+'">'+['Negative','Center','Positive'][i]+'</text><text x="185" y="'+y+'" text-anchor="end">'+deg(v)+'</text><rect x="204" y="'+(y-11)+'" width="183" height="13" rx="3" fill="#28445e"/><rect x="204" y="'+(y-11)+'" rx="3" height="13" fill="'+['#ffaf86','#53e5c7','#9abaff'][i]+'" width="'+183*r.mass[i]+'"/><text text-anchor="end" x="470" y="'+y+'">'+pct(r.mass[i])+'</text>'
   }
   $('mixture').innerHTML=svg
   for(const [i,p] of r.tilt_prob.entries())row('tipTable',[bodies[i],...p.map(pct)])
   text('alternatives','On this fixed set the proposal was '+number(d.proposed)+'. Removing one term at a time gives '+Object.entries(q.other).map(([mode,idx])=>names[mode]+' '+number(idx)).join(' · ')+'. These are rankings only.')
 }
 $('candidate').onchange=showCost
 function change(i,k=5){
   $('trial').selectedIndex=i
   $('stroke').value=k
   const r=layouts[i]
   $('step').value=k
   $('back').disabled=!k
   $('forward').disabled=k===5
   $('linkTrial').href='descent.html?layout='+r.split+'-'+r.case+'&push='+k+'#trials'
   $('raw').href='https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/reference/descent/paired/'+r.split+'/full-'+String(r.case).padStart(3,'0')+'.json'
   for(let j=0;j<layouts.length;j++)$('start'+j).setAttribute('aria-pressed',String(j===i))
   for(const j of [0,1]){
     pairedScene(study,r,j,k)
     const a=r.arms[j]
     if(a.abort&&k>a.moves.length)text('metric'+j,'After withdrawal · Error '+mm(a.miss)+' · Peak drift '+mm(a.peak))
   }
   const q=r.search[k],d=q?.d
   const prefix=title(r)+' · '+(k?'Push '+k:'Start')+'. '
   const explanation=!k?'Both policies start from the assigned poses.':k===1?'The first push is a common probe.':!q?'No search at this step.':!d?'No contact passed the inherited verifier.':
    'The original ranking chose '+number(d.prior)+'. V128 proposed '+number(d.proposed)+'. Final decision '+number(d.selected)+'.'
   text('decision',prefix+explanation+(r.arms[1].ms[k-1]!=null?' Planning took '+ms(r.arms[1].ms[k-1])+'.':''))
   const probe=r.probe
   text('probe','Before any new control rule could intervene, the two probe commands differed by up to '+probe.command_mm.toFixed(3)+' mm in XY. The largest body separation after the probe was '+probe.postprobe_mm.toFixed(3)+' mm between runs. '+(probe.full.new_queue||probe.full.withdrawal?'V128 later changed a selection or withdrew on this layout.':'V128 kept its original queue choices throughout this run.'))
   text('costNote',d?metric(q.allowed,q.review.length)+' queues passed the original verifier. Inspect the new clearance and tilt terms.':'Select a push with at least one verified contact.')
   $('candidate').replaceChildren()
   for(const [j,entry] of (d?.rows||[]).entries())if(entry)$('candidate').add(new Option(number(j)+(entry.blocked?' · Blocked':d.selected===j?' · Executed':''),j))
   if(d)$('candidate').value=String(d.selected??d.proposed??d.prior)
   $('attempt').replaceChildren()
   for(const [j,view] of (d?.checks||[]).entries())$('attempt').add(new Option((j+1)+' · Contact '+number(view.index),j))
   showFrame()
   showCost()
   $('spin').replaceChildren()
   text('spinTitle',title(r)+' · Errors in degrees')
   for(const [j,name] of ['V123','V127','90% radius'].entries()){
     const tr=row('spin',[name,...[0,1,2,3].map(k=>r.errors[k]?r.errors[k][j].toFixed(2):'—')])
     if(j===1)r.errors.forEach((a,n)=>{if(a[1]>a[2])tr.cells[n+1].className='out'})
   }
 }
 pairedGrid({layouts,title,result,labels,colors,totals,change})
 const find=fn=>r=>Number(Object.keys(r.search).find(k=>r.search[k].d&&fn(r.search[k].d,r.search[k])))||0
 const complete=r=>r.errors.length===4?5:0
 const kinds={nextView:find(d=>d.checks.length),nextRetreat:find(d=>d.checks.some(c=>c.retreat)),
   nextBlind:find(d=>d.checks.some(c=>!c.visible.every(Boolean))),
   nextChanged:find(d=>d.prior!==d.selected),nextVeto:find(d=>d.rows.some(r=>r?.blocked)),nextLong:complete}
 const options=[['All trials',()=>2],['V128 gain',r=>result(r)===2?5:0],['V128 loss',r=>result(r)===1?5:0],
   ['New selection',kinds.nextChanged],['Blocked candidate',kinds.nextVeto],['Withdrawal',kinds.nextRetreat],
   ['Missing pose',kinds.nextBlind],['Four steps',complete]]
 function jump(fn){
   const start=$('trial').selectedIndex
   for(let j=1;j<=layouts.length;j++){
     const i=(start+j)%layouts.length,k=fn(layouts[i])
     if(k){change(i,k);return}
   }
 }
 for(const [id,fn] of Object.entries(kinds)){
   $(id).disabled=!layouts.some(fn)
   $(id).onclick=()=>{
     jump(fn)
     if(id==='nextVeto'){
       $('candidate').value=String(selected().d.rows.findIndex(q=>q?.blocked))
       showCost()
     }
     if(id==='nextBlind'){
       $('attempt').selectedIndex=selected().d.checks.findIndex(c=>!c.visible.every(Boolean))
       showFrame()
     }
   }
 }
 for(const [i,[name,fn]] of options.entries()){
   const n=layouts.filter(fn).length,opt=new Option(name+' · '+n,i)
   opt.disabled=!n
   $('filter').add(opt)
 }
 $('filter').onchange=$('next').onclick=()=>jump(options[$('filter').selectedIndex][1])
 $('trial').onchange=()=>change($('trial').selectedIndex)
 $('stroke').oninput=()=>change($('trial').selectedIndex,step())
 $('back').onclick=()=>change($('trial').selectedIndex,step()-1)
 $('forward').onclick=()=>change($('trial').selectedIndex,step()+1)

 const won=b=>!b.stay.success&&b.swap.success
 const lost=b=>b.stay.success&&!b.swap.success
 text('branchNote','We executed both choices at '+branches.length+' restored states. Switching the contact gained '+branches.filter(won).length+' passes and lost '+branches.filter(lost).length+'. These actions supplied rewards for learning. They do not enter the independent trials.')
 for(const [i,b] of branches.entries())$('branch').add(new Option(title({...b,case:b.source})+' · Push '+b.push,i))
 function branch(i){
   $('branch').selectedIndex=i
   $('branchRows').replaceChildren()
   const b=branches[i]
   for(const [j,a] of [b.stay,b.swap].entries()){
     const tr=row('branchRows',[j?'Alternate':'Original',a.miss_mm.toFixed(2),a.peak_mm.toFixed(2),a.reward.toFixed(3)])
     if(a.success)tr.className='win96'
   }
   text('return','Return changed by '+(b.swap.reward-b.stay.reward).toFixed(3)+'. '+(won(b)?'Only the alternative passed.':lost(b)?'Only the original passed.':b.stay.success?'Both passed.':'Neither passed.'))
 }
 $('branch').onchange=()=>branch($('branch').selectedIndex)
 for(const [id,fn] of [['nextBranch',()=>true],['branchWin',won],['branchLoss',lost]]){
   $(id).disabled=!branches.some(fn)
   $(id).onclick=()=>{
     const start=$('branch').selectedIndex
     for(let j=1;j<=branches.length;j++){
       const i=(start+j)%branches.length
       if(fn(branches[i])){branch(i);return}
     }
   }
 }
 branch(0)
 const buttons=document.querySelectorAll('[data-film]')
 function film(k){
   const m=$('movie'),stem='v128-'+k+'-pair'
   for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.film===k))
   m.pause()
   m.poster=stem+'.png'
   m.src=stem+'.mp4'
   $('direct').href=m.src
   if(k==='retreat'){
     text('filmNote','Historical Low 016 · One controlled approach from a restored state, excluded from the 108 pairs.')
     $('toCase').href='#practice'
     text('toCase','Inspect the withdrawal ↓')
     $('toCase').onclick=null
     if($('trial').selectedIndex<0||!$('decision').textContent)change(films.action.i,films.action.push)
   }else{
     const {i,push}=films[k],r=layouts[i]
     text('filmNote',title(r)+' · '+r.arms.map((a,j)=>(j?'V128':'V124')+' finished '+mm(a.miss)+' from the goal with '+mm(a.peak)+' peak drift.').join(' '))
     $('toCase').href='#trials'
     text('toCase','Inspect this trial ↓')
     $('toCase').onclick=()=>change(i,push)
     change(i,push)
   }
 }
 for(const b of buttons)b.onclick=()=>film(b.dataset.film)
 const params=new URLSearchParams(location.search),key=params.get('film')
 film(Array.from(buttons).some(b=>b.dataset.film===key)?key:'action')
 const i=layouts.findIndex(r=>r.split+'-'+r.case===params.get('layout'))
 if(i>=0)change(i,/^[0-5]$/.test(params.get('push'))?Number(params.get('push')):5)
}
startDescent(descent128)
