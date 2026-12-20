'use strict'

;(() => {
  const el = id => document.getElementById(id)
  const rows = paired52.cases
  const classes = ['neither', 'oldOnly', 'newOnly', 'both']
  const labels = ['Neither', 'V46 only', 'V52 only', 'Both']
  const category = r => Number(r[2][2]) + 2 * Number(r[3][2])
  const name = r => (r[0] === 'low' ? 'Low ' : 'High ') + String(r[1]).padStart(3,'0')
  const film = el('comparison')
  const films = {
    action: 'Low 018 · Recorded-state replay. Both controllers reach the goal. Only V52 keeps both neighbors inside their limits.',
    low: 'Low 000 · Original Isaac Sim recording. Franka moves an obstacle but ends 20.89 mm from its goal.',
    high: 'High 000 · Original Isaac Sim recording. V52 holds peak drift below 20 mm but misses the goal by 17.59 mm.'
  }

  for (const [tag,info] of [['old',paired52.v46], ['new',paired52.full]]) {
    el(tag+'Count').textContent = info.passed + ' / ' + rows.length
    el(tag+'Time').textContent = info.p95.toFixed(2) + ' ms'
  }
  const total = rows.filter(r => r[4].length).length
  el('verdict').textContent = 'The model changed at least one proposed push in ' + total +
    ' layouts. The targets were 60 passes and search p95 under 120 ms. Timing excludes sensing and arm motion.'

  const buttons = []
  let current = 0
  function select(index, focus = false) {
    current = (index + rows.length) % rows.length
    const r = rows[current]
    buttons.forEach((b,i) => {
      b.tabIndex = i === current ? 0 : -1
      b.setAttribute('aria-pressed',String(i === current))
    })
    el('layoutName').textContent = name(r)
    const body = el('pairedMetric')
    body.replaceChildren()
    for (const [model,values] of [['V46',r[2]],['V52',r[3]]]) {
      const line = body.insertRow()
      const heading = document.createElement('th')
      heading.textContent = model
      line.append(heading)
      for (const [value,bound] of [[values[0],10],[values[1],20]]) {
        const cell = line.insertCell()
        cell.textContent = value.toFixed(2) + ' mm'
        if (value > bound) cell.className = 'excess'
      }
      line.insertCell().textContent = values[2] ? 'Pass' : 'Fail'
    }
    el('actionChange').textContent = 'V52 executed ' + r[3][3] +
      (r[3][3] === 1 ? ' push. ' : ' pushes. ') +
      (r[4].length ? 'The model changed the proposed command on ' +
      (r[4].length === 1 ? 'stroke ' : 'strokes ') + r[4].join(', ') + '.' :
      'The model retained the proposed first command at every search.')
    el('decisionLog').href = 'https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/reference/continual/paired/' +
      r[0] + '/full-' + String(r[1]).padStart(3,'0') + '.json'
    if (focus) buttons[current].focus()
  }

  for (const i of [3,2,1,0]) {
    const key = document.createElement('span')
    key.className = classes[i]
    key.textContent = labels[i] + ' ' + rows.filter(r => category(r) === i).length
    el('legend').append(key)
  }
  for (const surface of ['low','high']) {
    const caption = document.createElement('span')
    caption.textContent = surface === 'low' ? 'Low friction' : 'High friction'
    const grid = document.createElement('div')
    grid.className = 'cells'
    el('layouts').append(caption,grid)
    rows.forEach((r,i) => {
      if (r[0] !== surface) return
      const button = document.createElement('button')
      button.className = classes[category(r)]
      button.title = name(r) + ' · ' + labels[category(r)]
      button.setAttribute('aria-label',button.title)
      button.addEventListener('click',() => select(i))
      button.addEventListener('keydown',e => {
        const cols = getComputedStyle(grid).gridTemplateColumns.split(' ').length
        const step = {ArrowLeft:-1,ArrowRight:1,ArrowUp:-cols,ArrowDown:cols}[e.key]
        if (step) { e.preventDefault(); select(i+step,true) }
      })
      grid.append(button)
      buttons[i] = button
    })
  }
  el('back').addEventListener('click',() => select(current-1))
  el('next').addEventListener('click',() => select(current+1))
  const choices = document.querySelectorAll('[data-film]')
  for (const b of choices) b.addEventListener('click',() => {
    const group = b.dataset.film
    select(rows.findIndex(r => name(r) === films[group].slice(0,films[group].indexOf(' ·'))))
    if (b.getAttribute('aria-pressed') === 'true') return
    const playing = !film.paused
    film.pause()
    for (const option of choices) option.setAttribute('aria-pressed',String(b === option))
    film.poster = group + '-pair.png'
    film.src = group + '-pair.mp4'
    film.setAttribute('aria-label',films[group])
    el('filmLink').href = film.src
    el('filmCaption').textContent = films[group]
    if (playing) film.play().catch(() => {})
  })
  select(rows.findIndex(r => name(r) === 'Low 018'))
})()
