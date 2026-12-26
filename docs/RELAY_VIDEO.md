# V92 · When a better placement still fails

[Select a pair](../relay_render.py) · [Replay two cameras](../tools/relay_replay_video.py) · [Annotate live footage](../tools/relay_video.py) · [Rotation study](RELAY_WORLD.md)

The yellow target must finish within **10 mm** of the ring center. Neither neighbor may ever travel more than **20 mm** from its own starting position. Watch the two scores together. A late correction can recover a target miss, but it cannot undo a previous breach. The tables show **final target error / peak neighbor drift** in millimeters, with a joint pass in bold.

## Two outcomes from 108 paired layouts

| Layout | V46 | V92 | Files |
|---|---:|---:|---|
| West 011 · gained | 6.27 / 29.55 | **3.95 / 11.05** | [Film](../reference/relay/action-pair.mp4) · [Poster](../reference/relay/action-pair.png) · [Evidence](../reference/relay/action-pair.json) |
| West 017 · lost | **6.72 / 15.83** | 11.86 / 19.79 | [Film](../reference/relay/regression-pair.mp4) · [Poster](../reference/relay/regression-pair.png) · [Evidence](../reference/relay/regression-pair.json) |

Only V92 passed on six layouts. Only V46 passed on twelve. The selector looks separately in each group for a dispatched fallback, a revised fourth or fifth push, then any revised command. It breaks ties by lowest case number and then Low, High, West, East. Both films show deliberately selected outcomes. Use the [paired results](../reference/relay/scores/paired.json) for aggregate performance.

### West 011 · Both arms reach the ring

After the third push, [V46](../reference/relay/paired/west/v46-011.json) was 29.36 mm from the goal and [V92](../reference/relay/paired/west/full-011.json) was 29.44 mm away. Peak drift already differed by 6.15 mm. On the fourth push, both paddles touched only the target. The red neighbor still traveled 22.16 mm between the start and end of that stroke under V46. It crossed the trial limit at tick 2,225, about 9.27 seconds into the replay. Under V92 the red neighbor moved 11.05 mm during the fourth push.

All six gains occurred without a dispatched fallback or a change to the first command from scoring V92’s own candidate pool. This film shows a difference between two executions. It cannot attribute the gain to the added score terms.

### West 017 · A different approach still falls short

[Franka with V92](../reference/relay/paired/west/full-017.json) moved the red neighbor on push three. [V46](../reference/relay/paired/west/v46-017.json) waited until push four. By then V92 had the smaller target error, 21.00 against 32.08 mm. It also had less drift allowance left, 6.01 against 12.10 mm.

The last V92 decision shows the base stroke as a dashed arrow and the selected stroke as a solid arrow. Their starting points were 60.97 mm apart. The base scorer preferred candidate 0, but rotation and return costs together shifted the minimum to candidate 2. Both candidates passed the predictive drift check.

| Last V92 push | Base cost | Rotation | Return | Total cost | Predicted miss |
|---|---:|---:|---:|---:|---:|
| Candidate 0 | 19.979 | +0.210 | +0.039 | 20.228 | 16.34 mm |
| Candidate 2 | 20.041 | +0.085 | −0.213 | 19.913 | 14.34 mm |

Costs are in millimeter equivalents. Every feasible candidate predicted a miss, even the closest at 13.62 mm. The selected stroke finished 1.86 mm outside tolerance. Candidate 0 was never executed from this state. The replay cannot determine its actual outcome.

## Four original camera recordings

The first full-controller trial in each family was recorded live at 15 fps. Each 1600 × 900 film combines its studio view and most recent overhead RGB-D observation with a target-error curve from the separately executed V46 trial. The final card holds for three seconds. The camera frames were selected by schedule before outcomes were known.

| Layout | V46 | V92 | Live frames | Files |
|---|---:|---:|---:|---|
| Low 000 | **7.77 / 10.56** | 41.51 / 25.21 | 78 | [Film](../reference/relay/low-pair.mp4) · [Poster](../reference/relay/low-pair.png) |
| High 000 | **5.32 / 11.35** | **9.35 / 7.61** | 80 | [Film](../reference/relay/high-pair.mp4) · [Poster](../reference/relay/high-pair.png) |
| West 000 | **8.68 / 16.85** | 16.96 / 18.02 | 158 | [Film](../reference/relay/west-pair.mp4) · [Poster](../reference/relay/west-pair.png) |
| East 000 | 22.92 / 16.58 | 19.71 / 24.43 | 196 | [Film](../reference/relay/east-pair.mp4) · [Poster](../reference/relay/east-pair.png) |

**Low 000** shows why contact and drift need separate labels. V92 scored contact at 83.1% on push two but assigned just 2.0% to crossing 20 mm. The breach occurred at tick 954. **High 000** finished within both limits after just two pushes. **West 000** stopped after four pushes because the planner found no verified continuation within its drift constraint. **East 000** shows a fallback on push four after a rejected search. Its physical drift had already reached 24.43 mm on push three. The [rotation analysis](RELAY_WORLD.md) follows the fifth push in this same layout.

## Replay checks

Isaac Sim 6.2.0-rc.14 rendered 1,419 sampled states across both comparisons. Both films run at 30 fps on a 1920 × 1080 canvas. The simulation advanced zero physics steps in each replay.

| Replay | V46 samples | V92 samples | Max tool error | Pause ticks | Poster tick | Frames |
|---|---:|---:|---:|---|---:|---:|
| West 011 | 317 | 316 | 0.05211 mm | 896 and 2,152 | 2,216 | 497 |
| West 017 | 393 | 393 | 0.06129 mm | 896 and 2,768 | 2,824 | 573 |

All six movies passed full-stream decoding. The four original recordings and two replays total 1,762 frames, including the pauses and result cards.

The comparison films use the saved 240 Hz joint positions and body poses. A shared clock samples both streams every eight ticks and holds the shorter run at its endpoint. The two decision pauses each add 1.5 seconds. The result card adds three seconds. The replay checks both body and joint transforms, rejects a tool-center discrepancy above 0.10 mm and verifies that the simulation clock never advances. The evidence files include the input, checkpoint, frame-stream, movie and poster digests.

## Reproduce the films

Run the following commands from the repository root. Selection needs only the paired archive and Python dependencies. Rendering uses the Isaac Sim launcher. Encoding requires FFmpeg with libx264. Use fresh output directories for each run.

```powershell
$root = 'reference/relay'
$work = 'runs/v92-comparisons'
$sim = 'C:/omninverse/python.bat'
foreach ($direction in 'gain','loss') {
    python relay_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u relay_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $direction" }
    python -m tools.relay_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original studio JPEGs are temporary. The four compressed films and measured trajectories are archived. To record a new first trial in each family, run these commands. Fresh executions can produce different measurements.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v92-studio'
$model = 'reference/relay/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u relay_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.relay_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
