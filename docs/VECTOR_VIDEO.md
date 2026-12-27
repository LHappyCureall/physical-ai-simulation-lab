# V104 · When does the arm choose a learned stroke?

[Trial results](VECTOR_RESULTS.md) · [Comparison selector](../vector_render.py) · [Studio encoder](../tools/vector_video.py) · [Replay encoder](../tools/vector_replay_video.py)

Both controllers have five pushes, including a probe. A pass requires the yellow target to finish within **10 mm** of the goal center. Neither neighbor may move farther than **20 mm** from its starting center at any of the 240 physics ticks per second.

Watch the top-left inset in the V104 view on push two. The [generator](../vector_lab/learn.py) adds up to 16 candidate strokes to a conventional set. Gray segments show proposals dropped by the screen. Blue segments survived. The mint arrow marks the issued command in the same XY coordinates, including when a conventional stroke won. Each inset uses a common scale for the strokes within that decision. The lines describe proposed motion. Actual tool motion can change with RGB-D feedback.

A generated stroke counts as selected only if the intended body, start, end and duration match a retained proposal. A separate comparison inset appears when rescoring the V104 shortlist changes the winning first command. Its dashed arrow shows the alternative on the same observation. V46 in the other panel has its own observations and candidates. These comparisons show how the two executions unfolded. They cannot isolate which change caused a pass or failure.

## Two matched outcomes

| Layout | V46 error / peak drift | V104 error / peak drift | Files |
|---|---:|---:|---|
| Low 006 | 7.45 / 26.48 mm | **3.39 / 16.66 mm** | [Film](../reference/vector/action-pair.mp4) · [Poster](../reference/vector/action-pair.png) · [Evidence](../reference/vector/action-pair.json) |
| West 002 | **6.00 / 14.38 mm** | 45.13 / 16.73 mm | [Film](../reference/vector/regression-pair.mp4) · [Poster](../reference/vector/regression-pair.png) · [Evidence](../reference/vector/regression-pair.json) |

The selector inspected all 108 [paired layouts](../reference/vector/scores/paired.json). Thirteen passed only under V104 and eighteen only under V46. Within each group the selector preferred an executed learned stroke, followed by a feasible generated alternative, then a surviving proposal. A change of second command within the V104 shortlist wins ties, followed by ascending case number and family order. Both chosen runs executed a learned stroke. In each case the original winner on the V104 shortlist survived rescoring on every push. This is evidence about the source of the action, with no isolated effect attributable to a new scoring term.

### Low 006 · A smaller excursion leaves room to finish

Both arms had about 89 mm left after the probe. [V46](../reference/vector/paired/low/v46-006.json) reached the goal region on its second push. A neighbor crossed the drift limit at tick 979 (4.08 s) and reached 26.48 mm, costing V46 the placement.

[V104](../reference/vector/paired/low/full-006.json) retained 11 of 16 learned strokes among 80 candidates. Its learned second push was forecast to leave a 9.25 mm miss. The measured miss was 13.65 mm, almost entirely sideways. Peak drift stayed at 16.66 mm. The third push reduced the target error to 3.39 mm without increasing the peak.

### West 002 · Moving the neighbor late

[V46](../reference/vector/paired/west/v46-002.json) pushed the red neighbor on stroke two and spent its three remaining pushes on the target. The target miss dropped from 93.54 to 30.86, 21.12 and finally 6.00 mm.

[V104](../reference/vector/paired/west/full-002.json) kept 11 of 16 generated strokes from a pool of 79. Its selected learned stroke struck the target first. That left 48.69 mm of error, close to the 47.86 mm forecast. Push three reduced the lateral miss from 7.80 to 3.30 mm while increasing total error to 49.43 mm. Push four moved the red neighbor and left only one chance to reach the goal. The arm predicted a final miss of 43.39 mm. The measured miss was 45.13 mm.

The ALONG and ACROSS numbers are magnitudes with respect to the line from the initial target center to the goal. The evidence files preserve the signs and the measured impulse on each body. In this trial the fourth push made direct contact with the red neighbor, with 0.101 N·s of tool impulse and no direct impulse on the target.

## Four live studio recordings

The first V104 trial in each family was captured during execution at 15 fps. The 1600 × 900 films show the most recent RGB-D observation, tool adjustment and measured object motion. The distance trace includes the independent V46 run from the same start. The screen count includes both generated and conventional candidates. Each receives five travel variants on the GPU. The upper-left proposal inset shows only the learned set and the issued stroke.

After push two the lower-left readout gives the number of candidates retained and, when available, V102's probability of an orientation error above 30° after the current action. A skipped call indicates a gap in the rankings that exceeds the largest possible effect of the angular cost. The final card uses the exact last physics tick for the metrics and holds the nearest earlier camera frame.

| Layout | V46 error / drift | V104 error / drift | Learned strokes kept | Studio frames | Files |
|---|---:|---:|---:|---:|---|
| Low 000 | 9.73 / 16.93 mm | 4.99 / 15.68 mm | 11/16 | 158 | [Film](../reference/vector/low-pair.mp4) · [Poster](../reference/vector/low-pair.png) |
| High 000 | 9.77 / 7.37 mm | 1.17 / 12.99 mm | 10/16 | 119 | [Film](../reference/vector/high-pair.mp4) · [Poster](../reference/vector/high-pair.png) |
| West 000 | 7.96 / 12.82 mm | 5.31 / 15.92 mm | 13/16 | 120 | [Film](../reference/vector/west-pair.mp4) · [Poster](../reference/vector/west-pair.png) |
| East 000 | 0.99 / 11.70 mm | 6.33 / 7.95 mm | 10/16 | 80 | [Film](../reference/vector/east-pair.mp4) · [Poster](../reference/vector/east-pair.png) |

Both controllers passed all four examples. The family index was fixed before testing. Use the [full study](VECTOR_RESULTS.md) to judge success rates.

- [Low 000](../reference/vector/paired/low/full-000.json) used a learned second stroke. It reduced target error from 90.77 to 25.20 mm. V104 completed placement on push four and V46 on push five.
- [High 000](../reference/vector/paired/high/full-000.json) had a feasible generated option, but a conventional stroke won on push two. A re-ranked third push cut the miss from 12.28 to 1.17 mm. V46 passed in two strokes.
- [West 000](../reference/vector/paired/west/full-000.json) retained 13 proposals at the GPU screen. None became a feasible finalist. V104 still reached the goal with two conventional strokes after the probe.
- [East 000](../reference/vector/paired/east/full-000.json) reached the goal with its first learned stroke after the probe. Target error fell from 87.88 to 6.33 mm. V46 took one more push and finished closer to the goal.

## Replay checks

For the two comparisons Isaac Sim 6.2.0-rc.14 restored the measured joint positions and three object poses without advancing physics. Each controller shares the same 240 Hz trial clock. The renderer took one sample every eight ticks plus the last recorded state. Once an arm stops, its view stays still. Each film holds two decisions for an extra 1.5 seconds each, then holds the result for three seconds. The table lists the maximum tool center point discrepancy across both views.

| Film | V46 views | V104 views | Maximum discrepancy | Held ticks | Encoded frames |
|---|---:|---:|---:|---|---:|
| Low 006 | 161 | 238 | 0.04807 mm | 896 and 1,536 | 418 |
| West 002 | 393 | 392 | 0.06114 mm | 896 and 2,760 | 573 |

The comparison films run at 1920 × 1080 and 30 fps. Their JSON records link the source trajectories, learned checkpoints, camera sequences, posters and movies by checksum. [Tests](../tests/test_vector_video.py) check case selection, distinguish an available alternative from an executed stroke and reject a command with altered coordinates. All six published streams passed full decoding.

## Reproduce the films

Run the following commands from the repository root. Selection needs only the paired archive and Python dependencies. Rendering uses the Isaac Sim launcher. Encoding requires FFmpeg with libx264. Use fresh output directories for each run.

```powershell
$root = 'reference/vector'
$work = 'runs/v104-comparisons'
$sim = 'C:/omninverse/python.bat'
foreach ($direction in 'gain','loss') {
    python vector_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u vector_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $direction" }
    python -m tools.vector_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original studio JPEGs are temporary. The four compressed films and measured trajectories are archived. To record a new first trial in each family, run these commands. Fresh executions can produce different measurements.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v104-studio'
$model = 'reference/vector/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u vector_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.vector_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
