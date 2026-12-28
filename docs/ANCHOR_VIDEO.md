# V108 · When does Franka fall back?

[Trial results](ANCHOR_RESULTS.md) · [Comparison selector](../anchor_render.py) · [Studio encoder](../tools/anchor_video.py) · [Replay encoder](../tools/anchor_replay_video.py)

Both controllers get five pushes including the opening probe. The yellow target must finish within **10 mm** of the goal. Both neighbors must stay within **20 mm** of their initial centers throughout the entire experiment. Displacement counts at every physics tick, including excursions that later reverse.

Watch the support gauge on push two. Its white line marks a cutoff learned on historical trials. If the score falls below the cutoff and conventional candidates are available, the planner sets aside the generated strokes and restores the full conventional pool for review. Otherwise, generated and conventional options can compete. The gauge measures support for a learned action on this layout. It does not forecast the probability of completing the placement.

The [selector](../anchor_render.py) checks support, threshold, candidate provenance and the final command. It also checks whether angular uncertainty on one stroke triggered a larger search on the next. The two controllers start from the same physical layout and then see their own camera observations. A fallback to conventional proposals still uses V108's verification and ranking. Comparing two realized routes cannot isolate the effect of the admission rule.

## Two matched outcomes

Six of the 108 layouts passed only under V108. Eleven passed only under V46. Within each group the selector favors an executed fallback, then an executed learned stroke, then a feasible learned alternative. It next favors a later increase in search budget and a change to the second command. Ties resolve by case number and family. These selected comparisons illustrate mechanisms. The [full paired study](ANCHOR_RESULTS.md) measures success rates.

| Layout | V46 final error / peak drift | V108 final error / peak drift | Support on push two | Files |
|---|---:|---:|---:|---|
| West 002 | 12.31 / 14.68 mm | **1.03 / 11.25 mm** | 62.1% | [Film](../reference/anchor/action-pair.mp4) · [Measurements](../reference/anchor/action-pair.json) |
| High 010 | **4.74 / 17.24 mm** | 30.50 / 40.38 mm | 63.0% | [Film](../reference/anchor/regression-pair.mp4) · [Measurements](../reference/anchor/regression-pair.json) |

### West 002 · Making room before moving the target

[![Matched West 002 execution](../reference/anchor/action-pair.png)](../reference/anchor/action-pair.mp4)

V46 pushed the target on the second stroke and moved the red neighbor on the third. Its fourth push left the target 56.11 mm away. Its final push closed the distance along the goal line but left a 12.11 mm lateral miss.

V108 set aside 16 generated strokes on push two and restored all 60 conventional candidates. The dashed and solid arrows show two approaches to the **same red neighbor** in the V108 candidate pool. The chosen stroke moved that neighbor 10.20 mm while leaving the target 102.65 mm from the goal.

The third push halved the distance but left 47.19 mm of lateral error. Its predicted angular radius of 28.26° triggered six more review slots on push four. V108 retained 42 of 51 candidates and cut the lateral error to 0.52 mm. One final push reduced the total miss from 13.35 to 1.03 mm.

### High 010 · Underestimating a neighbor's motion

[![Matched High 010 execution](../reference/anchor/regression-pair.png)](../reference/anchor/regression-pair.mp4)

Both arms aimed at the target on the second push and the red neighbor on the third. V108 set aside 16 generated strokes and restored 68 conventional candidates. By the end of its second push, the neighbor had already moved 11.23 mm from the start.

On push three, V108 forecast 16.31 mm of peak drift. The measured displacement crossed 20 mm at tick 1,494 (6.225 seconds) and reached 40.38 mm. The recorded tool impulse on the neighbor was 1.316 N·s for V108 and 0.075 N·s for V46. The V108 trial ended after that push. V46 completed the task with a fourth stroke.

## Four live studio recordings

Case 000 was fixed before collecting each family. The 1600 × 900 films combine studio motion recorded at 15 fps with the latest overhead RGB-D image, target error, lateral miss and peak neighbor displacement. The goal-distance plot includes a separate V46 execution of the same layout. On push two, the support gauge reports the learned score and a 64.97% threshold rounded to one decimal place.

| Layout | V46 error / peak | V108 error / peak | Push two | Studio frames | Files |
|---|---:|---:|---|---:|---|
| Low 000 | **5.66 / 17.35 mm** | 22.63 / 2.65 mm | 75.0% · Learned | 196 | [Film](../reference/anchor/low-pair.mp4) · [Poster](../reference/anchor/low-pair.png) |
| High 000 | 19.49 / 14.09 mm | 10.62 / 19.95 mm | 82.3% · Learned | 196 | [Film](../reference/anchor/high-pair.mp4) · [Poster](../reference/anchor/high-pair.png) |
| West 000 | 12.82 / 9.81 mm | 23.16 / 14.71 mm | 54.4% · Fallback | 196 | [Film](../reference/anchor/west-pair.mp4) · [Poster](../reference/anchor/west-pair.png) |
| East 000 | **9.26 / 16.41 mm** | **3.36 / 13.92 mm** | 56.3% · Fallback | 157 | [Film](../reference/anchor/east-pair.mp4) · [Poster](../reference/anchor/east-pair.png) |

- [Low 000](../reference/anchor/paired/low/full-000.json) passed the goal region during the learned second push but ended that push 22.07 mm away. Three more attempts left a 22.16 mm overshoot along the goal line and 4.57 mm of lateral error.
- [High 000](../reference/anchor/paired/high/full-000.json) kept peak drift just 0.05 mm inside the limit. Nearly all the 10.62 mm miss was lateral, leaving the target 0.62 mm outside tolerance.
- [West 000](../reference/anchor/paired/west/full-000.json) set aside all 16 proposals and restored 61 conventional options. The final push reduced error by only 0.06 mm.
- [East 000](../reference/anchor/paired/east/full-000.json) also restored 61 candidates. The arm pushed the red neighbor on stroke two and kept the target in place. Two subsequent strokes cut the target miss from 84.33 to 25.54 and then 3.36 mm.

On later pushes the lower-left card shows how many strokes survived screening. When available, V106 reports the probability of an orientation error over 30° on the next step. A skipped estimate means that angular cost could not change the ranking. The final card holds the latest available studio image while reporting the exact terminal physics measurements.

## Replay checks

For the two comparisons Isaac Sim 6.2.0-rc.14 restored the measured joint positions and three object poses without advancing physics. Each controller shares the same 240 Hz trial clock. The renderer took one sample every eight ticks plus the last recorded state. Once an arm stops, its view stays still. Each film holds two decisions for an extra 1.5 seconds each, then holds the result for three seconds. The table lists the maximum tool center point discrepancy across both views.

| Film | V46 views | V108 views | Maximum discrepancy | Held ticks | Encoded frames |
|---|---:|---:|---:|---|---:|
| West 002 | 393 | 394 | 0.06168 mm | 896 and 2,152 | 574 |
| High 010 | 315 | 238 | 0.06074 mm | 896 and 1,528 | 495 |

The comparison films run at 1920 × 1080 and 30 fps. Their JSON records link the source trajectories, learned checkpoints, camera sequences, posters and movies by checksum. [Tests](../tests/test_anchor_video.py) check selection, verify that fallback excludes learned actions and reject a command with altered coordinates. All six published streams passed full decoding.

## Reproduce the films

Run the following commands from the repository root. Selection needs only the paired archive and Python dependencies. Rendering uses the Isaac Sim launcher. Encoding requires FFmpeg with libx264. Use fresh output directories for each run.

```powershell
$root = 'reference/anchor'
$work = 'runs/v108-comparisons'
$sim = 'C:/omninverse/python.bat'
foreach ($direction in 'gain','loss') {
    python anchor_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u anchor_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $direction" }
    python -m tools.anchor_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original studio JPEGs are temporary. The four compressed films and measured trajectories are archived. To record a new first trial in each family, run these commands. Fresh executions can produce different measurements.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v108-studio'
$model = 'reference/anchor/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u anchor_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.anchor_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
