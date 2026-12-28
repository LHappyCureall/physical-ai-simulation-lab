# V116 · Can Franka prepare for the last push?

[Paired results](RESERVE_RESULTS.md) · [Reachability](RESERVE_REACH.md) · [Angular model](RESERVE_WORLD.md) · [Selector](../reserve_render.py) · [Studio encoder](../tools/reserve_video.py) · [Replay encoder](../tools/reserve_replay_video.py)

Franka has five pushes including the probe. The yellow target must finish within 10 mm of the goal. Both neighbors must stay within 20 mm of their starting points at every physics tick. The comparison films show V112 on the left and V116 on the right. They start from the same physical layout and act on separate observations.

## How to read the overlays

- **Remaining budget.** Immediately before push three or four the controller estimates urgency and shortfall. Urgency of at least 40% or a predicted shortfall of at least 6 mm triggers a wider search. The card identifies an executed new stroke only if the chosen command matches a retained proposal. A triggered search can still choose a conventional command.
- **Short retry.** If the primary search fails its drift check, the controller can choose a shorter stroke from a separate pool. This fallback already existed in V112. The new early search happens before a primary rejection and still leaves at least one more action available.
- **Lift guard.** The V116 servo checks RGB-D measurements at a requested 15 or 30 Hz during the push and the beginning of release. It can reduce the forward command as a neighbor approaches the limit. During lift it can back away along the push direction. The readout counts measurements and changes to the requested XY offset. The displacement trace retains earlier excursions that later subside.
- **Spin warning.** The radius estimates a nominal 90% bound on orientation error. The tail score estimates the chance of exceeding 30°. A winner-only estimate means the ranking was already settled. A single estimate means only one finalist passed the drift check.

The arrows show commanded strokes. The traces use measured states. The top-down view centers the white goal ring at the same world coordinate in both panels. The two panels share a 240 Hz clock and the view of an arm that has finished stays still.

## Three comparisons on fresh layouts

Among 108 pairs, V116 alone passed eight and V112 alone passed six. The [selector](../reserve_render.py) ranks gains and losses separately. It prefers a newly executed third or fourth stroke, then an expanded search, a larger budget due to risk, and a change in the second command during ranking. It breaks ties by case number and family. The third film excludes the two selected pairs. Among the 93 remaining layouts that reached push three it favors a new stroke, then the largest immediate decrease in target error. Its filename retains the `retry` slot from earlier releases. Here the featured stroke belongs to the **early** search.

| Layout | V112 final error / peak drift | V116 final error / peak drift | Files |
|---|---:|---:|---|
| East 026 | 10.89 / 18.03 mm | **7.28 / 17.66 mm** | [Film](../reference/reserve/action-pair.mp4) · [Measurements](../reference/reserve/action-pair.json) |
| High 002 | **7.79 / 16.29 mm** | 24.62 / 19.55 mm | [Film](../reference/reserve/regression-pair.mp4) · [Measurements](../reference/reserve/regression-pair.json) |
| Low 006 | **2.09 / 10.34 mm** | **8.46 / 19.81 mm** | [Film](../reference/reserve/retry-pair.mp4) · [Measurements](../reference/reserve/retry-pair.json) |

### East 026 · A fourth push finishes the job

[![Matched East 026 executions](../reference/reserve/action-pair.png)](../reference/reserve/action-pair.mp4)

After three pushes, V112 was 22.02 mm from the goal and V116 was 21.84 mm away. V116 estimated a shortfall of 5.81 mm, below the 6 mm trigger. The urgency estimate of 50.4% still triggered the wider search. Sixteen of the 27 new proposals entered review. A new proposal led the original and final rankings and placed the target 7.28 mm from the goal.

The arm changed its requested offset by only 0.011 mm during that lift. V112 needed the fifth push and stopped 0.89 mm outside the tolerance. The two executions compare complete policies, so this difference alone cannot establish which component caused the gain.

### High 002 · Too little progress with two pushes remaining

[![Matched High 002 executions](../reference/reserve/regression-pair.png)](../reference/reserve/regression-pair.mp4)

The third V116 push forecast 11.34 mm of peak neighbor drift. The measured displacement reached 18.60 mm before lift and 19.55 mm during release. The film pauses after a 7.59 mm change in the requested XY offset. That number describes the control request. The actual object displacement is plotted below it.

For push four the lowest initial cost belonged to a red-neighbor command. The final ranking chose a new target command from the expanded search. The target error went from 29.50 to 26.53 mm. The last stroke left 24.62 mm. V112 had moved the red neighbor on push three and finished in four pushes.

### Low 006 · A 90.94 mm advance with little room left for drift

[![Matched Low 006 executions](../reference/reserve/retry-pair.png)](../reference/reserve/retry-pair.mp4)

V116 used push two on the red neighbor. Its target was still 105.88 mm from the goal. A predicted shortfall of 15.92 mm triggered the new search despite an urgency of only 24.0%. Twenty of 77 new proposals entered review. The chosen stroke cut the miss to 14.94 mm and left only 0.19 mm of the neighbor budget. One more stroke secured a pass.

V112 passed a push earlier, with 2.09 mm of final error and 10.34 mm of peak drift. The largest local advance in the selected group still produced the smaller safety margin.

## Four original studio recordings

Each family used case 000 for live recording. The studio view runs at 15 fps. The overhead inset shows the most recent RGB-D frame. The distance trace includes a separate V112 trial of the same layout. Each final result stays visible for three seconds.

| Layout | V112 error / peak (mm) | V116 error / peak (mm) | Servo frames / lift frames / lift changes | Studio frames | Files |
|---|---:|---:|---:|---:|---|
| Low 000 | **6.05 / <0.01** | **5.90 / <0.01** | 7 / 3 / 0 | 81 | [Film](../reference/reserve/low-pair.mp4) · [Poster](../reference/reserve/low-pair.png) |
| High 000 | **3.69 / 13.92** | **5.04 / 9.94** | 24 / 11 / 0 | 158 | [Film](../reference/reserve/high-pair.mp4) · [Poster](../reference/reserve/high-pair.png) |
| West 000 | **4.99 / 18.01** | **5.03 / 16.78** | 24 / 10 / 2 | 120 | [Film](../reference/reserve/west-pair.mp4) · [Poster](../reference/reserve/west-pair.png) |
| East 000 | **5.85 / 5.47** | **2.55 / 12.75** | 23 / 9 / 0 | 158 | [Film](../reference/reserve/east-pair.mp4) · [Poster](../reference/reserve/east-pair.png) |

- [Low 000](../reference/reserve/paired/low/full-000.json) ended after push two. Neither policy moved a neighbor by as much as 0.001 mm.
- [High 000](../reference/reserve/paired/high/full-000.json) shows a 24.71° angular radius on push two. That warning raised the third search limit to 34. A fourth stroke took the miss from 33.23 to 5.04 mm.
- [West 000](../reference/reserve/paired/west/full-000.json) includes five RGB-D updates during the third lift. Two changed the requested offset, by 2.14 and 0.30 mm. Peak drift rose from 14.98 to 16.78 mm during release.
- [East 000](../reference/reserve/paired/east/full-000.json) shows a learned second push. After a third stroke came within 9.85 mm of the physical goal, a fourth brought the target to 2.55 mm. The planner acts on observed poses, while the score uses physical positions.

## Replay checks

For the three matched comparisons, Isaac Sim 6.2.0-rc.14 restored the measured joint positions and the poses of all three objects without advancing physics. The renderer sampled every eight physics ticks and included the final state. Each movie pauses for 1.5 seconds twice. A lift correction of at least 0.01 mm replaces the first decision pause with a hold on the first camera sample following the largest update, provided that frame still shows the lift. The final result stays visible for three seconds. The maximum tool center point discrepancy uses the larger of the two camera runs.

| Layout | V112 views | V116 views | Maximum discrepancy | Held ticks | Encoded frames |
|---|---:|---:|---:|---|---:|
| East 026 | 393 | 316 | 0.05159 mm | 2,152 and 2,240 | 573 |
| High 002 | 316 | 393 | 0.04568 mm | 1,616 and 2,144 | 573 |
| Low 006 | 239 | 316 | 0.04875 mm | 896 and 1,512 | 496 |

The comparison films use 1920 × 1080 pixels at 30 fps. The JSON manifests include SHA-256 checksums of the measurements, camera sequences, model checkpoints, posters and movies. The [tests](../tests/test_reserve_video.py) verify selection, stroke provenance, warning provenance, lift cadence and the distinction between a primary search and a retry. All seven films passed full decoding.

## Reproduce the films

Run the following commands from the repository root. Selection needs only the paired archive and Python dependencies. Rendering uses the Isaac Sim launcher. Encoding requires FFmpeg with libx264. Use fresh output directories for each run.

```powershell
$root = 'reference/reserve'
$work = 'runs/v116-comparisons'
$sim = 'C:/omninverse/python.bat'
foreach ($direction in 'gain','loss','retry') {
    python reserve_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u reserve_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $direction" }
    python -m tools.reserve_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original studio JPEGs are temporary. The four compressed films and measured trajectories are archived. To record a new first trial in each family, run these commands. Fresh executions can produce different measurements.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v116-studio'
$model = 'reference/rescue/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u reserve_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.reserve_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
