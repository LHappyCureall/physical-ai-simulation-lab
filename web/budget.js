'use strict'

function filmLabels({movies,layouts},version) {
  const videos = {}
  for (const [film,i] of Object.entries(movies)) {
    const {split,index,arms} = layouts[i]
    const title = split[0].toUpperCase()+split.slice(1)+' '+String(index).padStart(3,'0')
    const replay = ['action','regression'].includes(film)
    const label = replay ? 'Recorded-state replay selected by outcome' : 'Original camera'
    const status = arms.map((arm,j) => {
      const [miss,drift] = arm.mm[arm.mm.length-1]
      const outcome = arm.ok ? 'passes' : 'fails'
      return (j?'V'+version:'V46')+' '+outcome+' with '+miss.toFixed(2)+' mm error and '+drift.toFixed(2)+' mm peak drift.'
    })
    videos[film] = [title,label+' · '+title+'. '+status.join(' ')]
  }
  return videos
}

if (typeof budget60 !== 'undefined') (() => {
  const videos = filmLabels(budget60,60)
  document.getElementById('btrialCaption').textContent = videos.low[1]
  compareTrials(budget60,60,'budget',videos)
})()
