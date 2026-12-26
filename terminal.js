'use strict'

function compareTrials({shapes, layouts, stats}, version, folder, movies, describe) {
  const root = document.getElementById(folder)
  const prefix = {56:'',60:'b',64:'c',68:'f',72:'y',76:'s',80:'d',84:'d',88:'d'}[version]
  const $ = id => root.querySelector('#'+prefix+id.replace('56',String(version)))
  const names = ['V46','V'+version]
  const select = $('pairPick')
  const stroke = $('stroke56')
  const num = v => v.toFixed(2)
  const pad = v => String(v).padStart(3,'0')
  const title = row => row.split[0].toUpperCase() + row.split.slice(1) + ' ' + pad(row.index)
  if (stats) {
    stats.forEach((s,i) => {
      const r = $('terminalStats').insertRow()
      for (const v of [names[i], s.passed + ' / 108', s.breaches, num(s.p95) + ' ms']) r.insertCell().textContent = v
    })
  }
  const options = ['Neither','V46 only',names[1]+' only','Both']
  layouts.forEach((row,i) => {
    const outcome = Number(row.arms[0].ok) + 2*Number(row.arms[1].ok)
    select.add(new Option(title(row) + ' · ' + options[outcome],i))
  })
  function draw(svg, cells, arm, k, scale) {
    const ns = 'http://www.w3.org/2000/svg'
    svg.replaceChildren()
    const add = (tag,attrs,parent=svg) => {
      const node = document.createElementNS(ns,tag)
      for (const [a,v] of Object.entries(attrs)) node.setAttribute(a,v)
      parent.append(node)
      return node
    }
    const scene = add('g',{transform:'translate(237 153) scale('+scale+' '+(-scale)+')'})
    const node = (tag,attrs) => add(tag,attrs,scene)
    for (let i=-Math.ceil(5/scale);i<Math.ceil(4/scale);i++) {
      node('path',{d:'M'+(i*50)+' -1000v2000 M-1000 '+(i*50)+'h2000',stroke:'#203551','stroke-width':.7})
    }
    const start = arm.poses[0]
    const position = arm.poses[k]
    const colors = ['#ffcf55','#ff806f','#65dcb7']
    cells.forEach((shape,j) => {
      const [x,y,a] = position.slice(j*3,j*3+3)
      const group = node('g',{transform:'translate('+x+' '+y+') rotate('+(a*180/Math.PI)+')'})
      for (const [dx,dy] of shape) add('rect',{x:dx-13,y:dy-13,width:26,height:26,rx:1.4,
        fill:colors[j],'fill-opacity':.87,stroke:'#101c30','stroke-width':.65},group)
    })
    cells.forEach((_,j) => {
      const points = arm.poses.slice(0,k+1).map(v=>v[j*3]+','+v[j*3+1]).join(' ')
      node('polyline',{points,stroke:'#071929','stroke-width':3.3,fill:'none'})
      node('polyline',{points,stroke:'white','stroke-width':1.4,fill:'none'})
      const attrs = {cx:j?start[j*3]:0,cy:j?start[j*3+1]:0,r:j?20:10,fill:'none'}
      node('circle',{...attrs,stroke:'#101c30','stroke-width':3})
      node('circle',{...attrs,stroke:'white','stroke-width':1.7,'stroke-dasharray':'4 3'})
      node('circle',{cx:position[j*3],cy:position[j*3+1],r:3.6,fill:'#101c30',stroke:'white','stroke-width':1.5})
    })
    add('path',{d:'M17 287h'+50*scale+'m0 -3v6m-'+50*scale+' -6v6',stroke:'white',fill:'none'})
    add('text',{x:17,y:279,fill:'white','font-size':12}).textContent = '50 mm'
  }
  function show() {
    const row = layouts[select.selectedIndex]
    const pick = Number(stroke.value)
    $('at56').textContent = pick === 0 ? 'Reset' : pick + ' / 5'
    const lines = []
    // Share a fixed scale across the two controllers and all push times.
    let scale = 1
    for (const a of row.arms) for (const p of a.poses) {
      for (let i=0;i<3;i++) {
        const x = p[3*i], y = p[3*i+1]
        const radius = Math.max(...shapes[row.split][i].map(c => Math.hypot(...c))) + 20
        scale = Math.min(scale, 151/(Math.abs(y)+radius), (x<0?235:131)/(Math.abs(x)+radius))
      }
    }
    row.arms.forEach((arm,index) => {
      const last = arm.poses.length-1
      const k = Math.min(last,pick)
      const [miss,drift] = arm.mm[k]
      const id = index ? 56 : 46
      draw($('map'+id),shapes[row.split],arm,k,scale)
      const readout = $('read'+id)
      readout.replaceChildren()
      for (const text of [num(miss)+' mm error', num(drift)+' mm peak']) {
        const value = document.createElement('span')
        value.textContent = text
        readout.append(value)
      }
      if (arm.actions) {
        $('action'+id).textContent = arm.actions[k]+(k ? ' · Push '+k : '')
      }
      if (k===last) lines.push(names[index]+(arm.ok?' passed':' failed')+' after '+k+(k===1?' push.':' pushes.'))
      else lines.push(names[index]+(drift>20?' has exceeded the drift limit.':' has '+(5-k)+' pushes available.'))
    })
    $('notes56').textContent = lines.join(' ')
    if (describe) describe(row,pick)
    $('decisions56').href = 'https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/reference/'+folder+'/paired/'+row.split+'/full-'+pad(row.index)+'.json'
  }
  function change(index,k) {
    select.selectedIndex = (index+layouts.length)%layouts.length
    stroke.value = k
    show()
  }
  $('pairBack').onclick = () => change(select.selectedIndex-1,stroke.value)
  $('pairNext').onclick = () => change(select.selectedIndex+1,stroke.value)
  $('fourth56').onclick = () => change(select.selectedIndex,4)
  $('end56').onclick = () => change(select.selectedIndex,5)
  select.onchange = show
  stroke.oninput = show
  const player = $('trialFilm')
  const buttons = root.querySelectorAll('[data-movie]')
  for (const b of buttons) b.onclick = () => {
    const kind = b.dataset.movie
    const [name,caption] = movies[kind]
    const index = layouts.findIndex(r => title(r)===name)
    if (index>=0) change(index,5)
    if (b.getAttribute('aria-pressed')==='true') return
    const running = !player.paused
    player.pause()
    buttons.forEach(item => item.setAttribute('aria-pressed',String(b===item)))
    player.poster = 'v'+version+'-'+kind+'-pair.png'
    player.src = 'v'+version+'-'+kind+'-pair.mp4'
    player.setAttribute('aria-label',caption)
    $('trialDownload').href = player.src
    $('trialCaption').textContent = caption
    if (running) player.play().catch(()=>{})
  }
  change(0,5)
  return change
}

if(typeof terminal56!=='undefined') compareTrials(terminal56,56,'terminal',{
    low: ['Low 000', 'Original camera · Low 000. Both policies pass. V56 uses one more push and limits peak drift to 10.94 mm.'],
    high: ['High 000', 'Original camera · High 000. V46 moves a neighbor too far. V56 stays inside the limit and falls short of the goal.'],
    action: ['Low 013', 'Recorded-state replay · Low 013. V56 changes its final approach and passes. V46 misses.'],
    regression: ['High 012', 'Recorded-state replay · High 012. V56 chooses a neighbor move on push four and fails the task. V46 passes.']
  })
