'use strict'

;(() => {
  const $ = id => document.getElementById(id)
  const labels = filmLabels(clearance64,64)
  $('ctrialCaption').textContent = labels.low[1]
  function describe(row,stroke) {
    const [before,after] = row.gaps
    const arm = row.arms[1]
    const k = Math.min(stroke,arm.actions.length-1)
    const note = $('cforecast')
    $('cgap').textContent = row.modified
      ? before.toFixed(2)+' → '+after.toFixed(2)+' mm'
      : after.toFixed(2)+' mm · unchanged'
    $('cprobe').textContent = row.early.map((early,j) =>
      (j?'V64':'V46')+(early?' touched early':' clear')).join(' · ')
    if (k<2) {
      note.textContent = 'The arm checks an 8 mm clearance before descending. The first push measures how the target responds.'
    } else {
      const {reach,extra,options,best} = row.forecasts[k-2]
      note.textContent = 'Push '+k+' · '+options+' feasible '+(options===1?'plan':'plans')+
        (k>=4?' after testing '+extra+' extra rays':'')+'. The model estimated a '+
        (100*reach).toFixed(1)+'% chance of joint success for the chosen plan.'
      if (best) {
        const mm = v => v===null ? 'no feasible plan' : v.toFixed(2)+' mm'
        note.textContent += ' Best predicted miss on the same observation was '+
          mm(best[0])+' with the smaller search and '+mm(best[1])+' with V64.'
      }
    }
  }
  const load = compareTrials(clearance64,64,'clearance',labels,describe)
  function cycle(id,test,stroke) {
    const matches = clearance64.layouts.map((row,i)=>test(row)?i:-1).filter(i=>i>=0)
    const button = $(id)
    if (!matches.length) {
      button.hidden = true
      return
    }
    button.textContent += ' ('+matches.length+')'
    button.onclick = () => {
      const selected = $('cpairPick').selectedIndex
      load(matches.find(i=>i>selected) ?? matches[0],stroke)
    }
  }
  cycle('crevised',row=>row.modified,1)
  cycle('cfailed',row=>row.forecasts[3]?.best[1]>10,5)
  cycle('crescue',row=>row.finish==='recovered',5)
  const film = new URLSearchParams(location.search).get('film')
  for (const b of document.querySelectorAll('#clearance [data-movie]')) {
    if (location.hash==='#clearance' && b.dataset.movie===film) b.click()
  }
})()
