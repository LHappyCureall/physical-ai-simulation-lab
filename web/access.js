'use strict'

function showAccess(push,forecast,option) {
  const field = document.getElementById('saccess')
  field.hidden = !option?.predicted
  if (field.hidden) return
  const label = document.getElementById('scomparison')
  function diagram(id,bits) {
    const container = document.getElementById(id)
    const box = container.querySelector('.lane-grid')
    box.replaceChildren()
    const number = container.querySelector('output')
    if (!bits) {
      number.textContent = '—'
      box.textContent = option.chosen ? 'Observation unavailable' : 'Alternative not executed'
      return
    }
    number.textContent = bits.split('1').length-1+' / 35'
    const offsets = ['−26','−12','0','12','26']
    function cell(value,kind) {
      const el = document.createElement('span')
      el.className = kind
      el.textContent = value
      box.append(el)
      return el
    }
    for (const title of ['mm',...offsets]) cell(title,'axis')
    ;['−28','−16','−7','0','7','16','28'].forEach((a,i)=>{
      cell(a+'°','axis')
      offsets.forEach((x,j)=>{
        const open = bits[i*5+j]==='1'
        const el = cell(open?'✓':'·',open?'lane-open':'lane-closed')
        const idx = i*5+j
        if (option.actual && option.predicted[idx]!==option.actual[idx]) el.classList.add('lane-change')
        el.title = a+'° / '+x+' mm · '+(open?'open':'blocked')
        el.setAttribute('aria-label',el.title)
      })
    })
  }
  diagram('spredicted',option.predicted)
  diagram('sactual',option.actual)
  document.getElementById('snext').textContent = 'After push '+push
  const budget = 'The '+forecast.tier+' search added '+forecast.via+' staging '+
    (forecast.via===1?'command':'commands')+' and '+forecast.moves+' neighbor '+
    (forecast.moves===1?'move. ':'moves. ')
  if (!option.actual) {
    label.textContent = budget+(option.chosen?'No next observation.':'Only the chosen action has a measured outcome.')
    return
  }
  const pred = [...option.predicted]
  const both = pred.filter((x,i)=>x==='1' && option.actual[i]==='1').length
  const lost = pred.filter((x,i)=>x==='1' && option.actual[i]==='0').length
  const gained = pred.filter((x,i)=>x==='0' && option.actual[i]==='1').length
  label.textContent = budget+both+' slots open in both grids, '+lost+
    ' only in the forecast and '+gained+' only in the observation.'
}
