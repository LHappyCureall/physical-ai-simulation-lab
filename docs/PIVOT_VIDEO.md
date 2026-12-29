# V136 · Three attempts and two new tests of Franka

[Watch seven films](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html#film) · [Evaluation](PIVOT_RESULTS.md) · [Training](PIVOT_POLICY.md) · [Running the study](PIVOT_CONTROL.md)

## Learn on restored states

[![Three third-push interventions on Low 016](../reference/pivot/branch-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=branch#film)

The [V133 recording](../reference/pivot/branch-pair.mp4) uses three physical continuations of Low 016, a historical V132 layout. Left and right refer to the direction of the command. The original endpoint missed the goal by 16.54 mm at the end of the trial. Shifting it 4 mm left led to an 8.12 mm miss. That difference includes any later closed-loop actions. [Scrub all 24 starts](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html#branches) to find losses as well.

## Compare controllers on independent starts

The left panel shows V132. The right shows V136. Both use the same first push and can choose different second pushes. Final distance and peak drift are in millimeters. A pass requires at most 10 and 20 respectively.

| Recording | Layout | V132 distance / peak | V136 distance / peak |
|---|---|---:|---:|
| [Gain](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=action#film) · [MP4](../reference/pivot/action-pair.mp4) · [Audit](../reference/pivot/action-pair.json) | West 000 | 20.45 / 12.28 | 2.97 / 12.86 |
| [Regression](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=regression#film) · [MP4](../reference/pivot/regression-pair.mp4) · [Audit](../reference/pivot/regression-pair.json) | High 023 | 5.53 / 14.15 | 8.86 / 23.43 |

The [selection rule](../pivot_render.py) requires a unique joint pass and at least one V136 approach. It prioritizes a generated contact, then a third push, then the largest change in nominal starting or ending position at corresponding indices. Case number and family break ties. None of the nine issued shifts produced a discordant pass on this panel. The two clips illustrate the combined strategy. The [full comparison](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html#trials) contains five gains and six losses.

The three comparison films replay recorded joints and body transforms in Isaac Sim with zero new physics steps. Each uses a shared 240 Hz timeline, 30 fps playback and fourfold slow motion around contact. A stopped arm holds its final measured pose. Pauses on the approach show the recorded RGB exposures, with the oblique image only when requested. An inset pose count can remain below three even after the second view. In High 023 both targets finish inside the goal but the V136 arm moves a neighbor past its limit.

## Inspect a learned command

[High 000](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=high#film) is a different high-friction example. The controller expected 9.37 mm drift. It saw a peak of 27.16 mm during the lift. [Compare all nine issued alternatives](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?issued=high-0#drift) with the measured third-push histories.

[Low 000](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=low#film) · [MP4](../reference/pivot/low-pair.mp4)  /  [High 000](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=high#film) · [MP4](../reference/pivot/high-pair.mp4)  /  [West 000](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=west#film) · [MP4](../reference/pivot/west-pair.mp4)  /  [East 000](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=east#film) · [MP4](../reference/pivot/east-pair.mp4)

The four case 000 films use the original 15 fps V136 studio camera recorded during each run. They overlay the paired V132 trace. The final three seconds hold the result. The camera and the physics record use different sample rates. The servo request describes a requested contact correction. The object's actual motion can differ.

## Reproduce

Use the [analysis environment](PIVOT_CONTROL.md) with FFmpeg and libx264. The [branch protocol](PIVOT_BRANCHES.md) includes instructions for rendering Low 016. To verify all three comparisons without starting Isaac Sim, run the following.

```powershell
$root = 'reference/pivot'
python -B -m tools.pivot_fork_video "$root/branches"
python -B -m tools.pivot_replay_video $root --verify
python -B pivot_render.py $root --direction gain --select
python -B pivot_render.py $root --direction loss --select
```

For new renders use a fresh output directory and FFmpeg with libx264. The source state and comparison rules are fixed. Renderer and encoder versions can affect pixels.

```powershell
$sim = 'C:/omninverse/python.bat'
$work = 'runs/v136-comparisons'
foreach ($direction in 'gain','loss') {
    & $sim -B -u pivot_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE) { throw "Render failed for $direction" }
    python -B -m tools.pivot_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE) { throw "Encode failed for $direction" }
}
python -B -m tools.pivot_replay_video $root --out "$work/video" --verify
```

The raw studio JPEGs stay in local recording directories. To create fresh studio footage, run the [paired panel with `--studio`](PIVOT_CONTROL.md#rerun-in-isaac-sim) under `$dest` and encode it before cleaning local frames.

```powershell
foreach ($family in 'low','high','west','east') {
    python -B -m tools.pivot_video $dest $family
}
```
