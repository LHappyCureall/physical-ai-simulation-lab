'use strict'

;(() => {
  const videos = {}
  const {movies,layouts} = budget60
  for (const [film,i] of Object.entries(movies)) {
    const {split,index,arms} = layouts[i]
    const title = split[0].toUpperCase()+split.slice(1)+' '+String(index).padStart(3,'0')
    const replay = ['action','regression'].includes(film)
    const label = replay ? 'Recorded-state replay selected by outcome' : 'Original camera'
    const status = arms.map((arm,j) => {
      const [miss,drift] = arm.mm[arm.mm.length-1]
      const outcome = arm.ok ? 'passes' : 'fails'
      return (j?'V60':'V46')+' '+outcome+' with '+miss.toFixed(2)+' mm error and '+drift.toFixed(2)+' mm peak drift.'
    })
    videos[film] = [title,label+' · '+title+'. '+status.join(' ')]
  }
  document.getElementById('btrialCaption').textContent = videos.low[1]
  compareTrials(budget60,60,'budget',videos)
})()
