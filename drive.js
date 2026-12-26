'use strict'

function renderRanking(forecast,stroke,version) {
  const root = document.getElementById('dranking')
  root.hidden = !forecast?.choices
  if(root.hidden) return
  const $ = key => document.getElementById('d'+key)
  const {choices,options,changes} = forecast
  const policy = $('without')
  const real = options[choices.full]
  const name = ['Target','Red neighbor','Green neighbor']
  const mm = value=>value.toFixed(2)+' mm'
  const line = (p,n)=>'Plan '+(n+1)+' · '+name[p.body]
  function paint() {
    const key = policy.value
    const index = choices[key]
    const other = options[index]
    const different = changes.includes(key)
    $('decision').textContent = different ? 'Different first push' :
      index===choices.full ? 'Same plan' : 'Same first push, different continuation'
    $('decision').classList.toggle('reversed',different)
    $('pushId').textContent = 'Push '+stroke+' · Fixed candidates'
    const table = $('rankRows')
    table.replaceChildren()
    for (let i=0;i<options.length;i++) {
      const plan = options[i]
      const tr = table.insertRow()
      let col = tr.insertCell()
      const action = document.createElement('button')
      action.textContent = line(plan,i)
      action.title = 'Show this forecast in the top view'
      action.onclick = () => {
        $('option').selectedIndex=i
        $('option').onchange()
      }
      col.append(action)
      for (const mode of ['full',key]){
        col = tr.insertCell()
        const win = choices[mode]===i
        col.classList.toggle('first',win)
        col.textContent = (win?'✓ ':'')+plan.costs[mode].toFixed(2)
      }
    }
    $('rankNote').textContent = (different ?
      'V'+version+' sent '+line(real,choices.full)+'. The comparison favors '+line(other,index)+'.' :
      'Both scores favor the same initial paddle stroke.')+
      ' The search rejected '+forecast.removed+' starts for clearance and generated '+forecast.inverted+' inverse proposals.'
    $('distance').textContent = stroke===4 ?
      'After this action the model projects up to '+mm(real.capacity)+' toward the goal. The closest reachable finish is estimated at '+mm(real.residual)+' from the goal.'+
        (forecast.observed==null?'':' Recomputing from the next RGB-D frame gives '+mm(forecast.observed)+'.') :
      'The selected paddle start has '+mm(real.gap)+' of estimated clearance. Its risk penalty is '+mm(real.guard)+' in the planner cost.'
    const svg = $('commands')
    const a = real.stroke, b = other.stroke
    const points = [...a,...b,[0,0]]
    const xmin = Math.min(...points.map(p=>p[0])), xmax = Math.max(...points.map(p=>p[0]))
    const ymin = Math.min(...points.map(p=>p[1])), ymax = Math.max(...points.map(p=>p[1]))
    const scale = Math.min(304/Math.max(xmax-xmin,1),105/Math.max(ymax-ymin,1))
    const xy = ([x,y])=>[172+(x-(xmax+xmin)/2)*scale,74-(y-(ymax+ymin)/2)*scale]
    const attrs = (id,kv)=>{
      const node = svg.querySelector(id)
      for(const [k,v] of Object.entries(kv)) node.setAttribute(k,v)
    }
    const [cx,cy]=xy([0,0])
    attrs('circle',{cx,cy})
    for(const [id,pair] of [['.sent',a],['.whatif',b]]) {
      const [x1,y1]=xy(pair[0]), [x2,y2]=xy(pair[1])
      attrs(id,{x1,y1,x2,y2,visibility:id==='.whatif'&&!different?'hidden':'visible'})
    }
    svg.setAttribute('aria-label', $('decision').textContent+'. Solid teal is the issued stroke. Dashed amber shows a differing comparison stroke. The ring marks the goal center.')
  }
  policy.onchange=paint
  paint()
}

function setupSweep(panel, select, version) {
  const pick = document.getElementById('dsweep')
  const table = document.getElementById('dranges')
  const link = document.getElementById('dlocate')
  const note = document.getElementById('drangeNote')
  panel.forEach((row,i) => {
    const tag = row.split[0].toUpperCase()+row.split.slice(1)+' '+String(row.case).padStart(3,'0')
    pick.add(new Option(tag,i))
  })
  pick.onchange = () => {
    const row = panel[pick.selectedIndex]
    link.onclick = () => {
      select(row.layout,3)
      document.getElementById('dtrace'+version).scrollIntoView({block:'center'})
    }
    table.replaceChildren()
    row.trials.forEach((shot,j) => {
      const tr = table.insertRow()
      const hit = shot.measured_mm===row.max_mm
      const values = [String.fromCharCode(65+j)+(j===(version===84?row.guarded:row.nominal)?' *':''),
        row.drive[j].toFixed(0),row.predicted[j].toFixed(1),
        shot.measured_mm.toFixed(1),shot.peak_mm.toFixed(1)]
      values.forEach((x,i) => {
        const td = tr.insertCell()
        td.textContent = x
        if(i===3 && hit) {
          td.className='current'
          td.textContent='✓ '+x
        }
        if(i===4 && shot.breach) {
          td.className='excess'
          td.textContent='↑ '+x
        }
      })
    })
    if (version===84) {
      const j = row.guarded
      const selected = j==null?'No command passed.':
        'The screen selected '+String.fromCharCode(65+j)+', which advanced '+
        row.trials[j].measured_mm.toFixed(2)+' mm and '+(row.trials[j].breach?
        'exceeded the limit.':'stayed within the limit.')
      note.textContent = row.available+' of 245 candidates cleared the geometry screen. '+
        row.admitted+' also met the estimated drift and risk limits. '+selected+
        (row.max_within_mm==null?' None of the four executions respected the drift limit.':
        ' Best compliant advance among the four was '+row.max_within_mm.toFixed(2)+' mm.')
      return
    }
    note.textContent = (row.learned_gap_mm===0?'A moved the target farthest.':
      'A fell '+row.learned_gap_mm.toFixed(2)+' mm short of the largest measured advance.')+
      ' The geometry screen admitted '+row.available+' of 140 strokes. '+(row.trials[0].breach?
      'A moved a neighbor beyond the limit.':'A stayed within the neighbor limit.')+
      (row.max_within_mm==null?' All four trials exceeded 20 mm of drift.':
      ' The best advance within the drift limit was '+row.max_within_mm.toFixed(2)+' mm.')
  }
  pick.onchange()
}
