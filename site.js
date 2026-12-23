'use strict'

const byId = id => document.getElementById(id)
const clip = byId('recording')
const annotated = byId('annotated')
const film = annotated.href
const choices = document.querySelectorAll('[data-clip]')
for (const button of choices) {
  button.addEventListener('click', () => {
    const name = button.dataset.clip
    if (button.getAttribute('aria-pressed') === 'true') return
    const playing = !clip.paused
    for (const item of choices) item.setAttribute('aria-pressed', String(item === button))
    clip.pause()
    clip.poster = 'v76-' + name + '.jpg'
    clip.src = 'v76-' + name + '.mp4'
    annotated.href = film.replace(/(low|high)-pair/, name + '-pair')
    clip.setAttribute('aria-label', name === 'high'
      ? 'Franka pushing the target on a high-friction surface in Isaac Sim'
      : 'Franka pushing the target on a low-friction surface in Isaac Sim')
    byId('caption').textContent = name === 'high'
      ? 'High 000 · V76 stops after four pushes, 31.91 mm from the goal. Peak neighbor drift is 18.17 mm.'
      : 'Low 000 · V76 uses all five pushes and finishes 11.45 mm from the goal. Peak neighbor drift is 19.52 mm.'
    if (playing) clip.play().catch(() => {})
  })
}

const copy = document.querySelector('[data-copy]')
copy.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(copy.dataset.copy)
    copy.textContent = 'Copied'
  } catch {
    const range = document.createRange()
    range.selectNodeContents(document.querySelector('code'))
    window.getSelection().removeAllRanges()
    window.getSelection().addRange(range)
    copy.textContent = 'Selected'
  }
  setTimeout(() => { copy.textContent = 'Copy' }, 2000)
})

const slider = byId('limit')
function score() {
  const limit = Number(slider.value)
  byId('value').textContent = limit + ' mm'
  byId('mode').textContent = limit === 20 ? 'Official limit' : 'Sensitivity check'
  let a = 0, b = 0, both = 0
  for (const [id, x, d, y, e] of trials) {
    const passA = x <= 10 && d <= limit
    const passB = y <= 10 && e <= limit
    a += Number(passA)
    b += Number(passB)
    both += Number(passA && passB)
    if (id === 'low-000') {
      byId('example').textContent = 'V48 Low 000 ' + (passB ? 'passes' : 'fails') +
        ' at ' + limit + ' mm. Goal error was ' + y.toFixed(2) +
        ' mm and peak neighbor displacement was ' + e.toFixed(2) + ' mm.'
    }
  }
  for (const [bar, count] of [['a', a], ['b', b]]) {
    byId(bar).style.width = (100 * count / trials.length) + '%'
    byId(bar + 'n').textContent = count + ' / ' + trials.length
  }
  byId('counts').textContent = both + ' passed both · ' + (a - both) + ' V46 only · ' +
    (b - both) + ' V48 only · ' + (trials.length - a - b + both) + ' neither'
}
slider.addEventListener('input', score)
byId('reset').addEventListener('click', () => { slider.value = 20; score() })
score()
