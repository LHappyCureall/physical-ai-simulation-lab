'use strict'

// Both studies use the same three bodies, goal frame, metric scale and timeline.
function pairedScene(study,r,side,step) {
  const mm=v=>v.toFixed(2)+' mm'
  const $=id=>document.getElementById(id)
  const $text=(id,txt)=>{$(id).textContent=txt}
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

function pairedGrid({layouts,title,result,labels,colors,totals,change}){
  const $=id=>document.getElementById(id)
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
}
