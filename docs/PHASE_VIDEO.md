# V140 · Watch the neighbor during lift

[Seven films](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html#film) · [All paired starts](PHASE_RESULTS.md) · [Physics and verification](PHASE_CONTROL.md)

[![West 002 on a shared physics clock](../reference/phase/peak-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?film=peak#film)

## Three recorded-state comparisons

V136 is on the left and V140 on the right. Each pair shares a measured probe. The numbers are the final target error and the largest neighbor drift in mm. Both limits have to hold. The final miss must be ≤10 mm and drift must stay ≤20 mm at every tick.

| Example | Layout | V136 error / peak | V140 error / peak |
|---|---|---:|---:|
| [Largest underestimate](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?film=peak#film) · [MP4](../reference/phase/peak-pair.mp4) · [Receipt](../reference/phase/peak-pair.json) | West 002 | 7.42 / 37.55 | 7.33 / 36.96 |
| [V140 gain](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?film=action#film) · [MP4](../reference/phase/action-pair.mp4) · [Receipt](../reference/phase/action-pair.json) | High 007 | 41.62 / 13.78 | 4.77 / 14.07 |
| [V140 loss](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?film=regression#film) · [MP4](../reference/phase/regression-pair.mp4) · [Receipt](../reference/phase/regression-pair.json) | Low 011 | 5.13 / 18.47 | 11.72 / 11.93 |

- **West 002.** On the second push the V140 forecast peaked at 11.70 mm. The recorded displacement reached 36.96 mm at tick 1025. [Compare the four phase peaks](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?contact=west-2-2&moment=3#drift). Both controllers reached the goal and both failed the drift test.
- **High 007.** The robot passed after a change of contact. Removing a price can change the selected proposal on the same menu. A new physical run is needed to estimate the effect on task success.
- **Low 011.** During the fifth approach the overhead camera lost all three poses. The oblique view recovered two. Franka withdrew without issuing a replacement. [Inspect the exposure at tick 2718](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?layout=low-11&push=5#vision). There is no fifth-stroke prediction-versus-execution curve for this withdrawal.

The [selector](../phase_render.py) ranks the first film by measured minus predicted peak displacement over each executed post-probe stroke. The other films require opposite outcomes and a V140 approach. They prioritize a different proposed command after removing one of the V138 prices, then the largest change of contact start or endpoint at a shared push index and finally the largest underprediction. Ties follow case number and family order. These are selected examples drawn from 108 pairs.

The main views replay measured arm joints and body transforms in Isaac Sim. Rendering advances zero physics steps. The insets use actual recorded camera exposures. The playback uses a common 240 Hz time base at 30 fps with a fourfold slowdown around the chosen approach. Pauses mark the exposure and a later point. Shorter recordings hold their final state. The V140 forecast panel shows the next stroke's predicted peaks, with the current phase highlighted. The bottom curves accumulate over the whole episode.

## Four studio recordings

[Low 000](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?film=low#film) · [MP4](../reference/phase/low-pair.mp4)  /  [High 000](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?film=high#film) · [MP4](../reference/phase/high-pair.mp4)  /  [West 000](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?film=west#film) · [MP4](../reference/phase/west-pair.mp4)  /  [East 000](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?film=east#film) · [MP4](../reference/phase/east-pair.mp4)

These clips always show case 000. The V140 studio view was recorded at 15 fps during execution. The paired V136 trace comes from the other continuation. All four V140 case 000 runs happened to pass, so use the [full panel](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html#trials) to assess success rates.

## Verify and reproduce

Using the [analysis environment](PHASE_CONTROL.md), run the following to check the three comparison recordings against the source archives and the selected timeline.

```powershell
$root = 'reference/phase'
python -B -m tools.phase_replay_video $root --verify
python -B phase_render.py $root --direction peak --select
```

For new renders use a fresh output directory and FFmpeg with libx264. The source state and comparison rules are fixed. Renderer and encoder versions can affect pixels.

```powershell
$sim = 'C:/omninverse/python.bat'
$work = 'runs/v140-comparisons'
foreach ($direction in 'peak','gain','loss') {
    & $sim -B -u phase_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE) { throw "Render failed for $direction" }
    python -B -m tools.phase_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE) { throw "Encode failed for $direction" }
}
python -B -m tools.phase_replay_video $root --out "$work/video" --verify
```

The raw studio JPEGs stay in local recording directories. To create fresh studio footage, run the [paired panel with `--studio`](PHASE_CONTROL.md#rerun-in-isaac-sim) under `$dest` and encode it before cleaning local frames.

```powershell
foreach ($family in 'low','high','west','east') {
    python -B -m tools.phase_video $dest $family
}
```
