# V112 · How Franka retries a rejected plan

[Paired results](RESCUE_RESULTS.md) · [Angular model](RESCUE_WORLD.md) · [Selector](../rescue_render.py) · [Studio encoder](../tools/rescue_video.py) · [Replay encoder](../tools/rescue_replay_video.py)

The yellow target must finish within 10 mm of the goal, while both neighbors must stay within 20 mm of their starting positions at every physics tick. The arm has five pushes including the probe. The new recovery search never adds a sixth push.

Watch for three decisions in the [planner](../rescue_lab/planner.py).

1. **Widen the search.** On push two the V110 gauge shows support for a learned stroke. Its white line marks the learned cutoff. Low support adds eight review slots, giving conventional candidates first claim on the extra space. A learned stroke can still win.
2. **Retry after rejection.** If every primary candidate fails the drift check, V109 tries shorter pushes directed at the target. It considers fifteen headings, five lateral offsets and three travel scales. Geometry filters the candidates before the planner keeps up to sixteen for review. A successful retry means a stroke passed the predicted drift check. Its actual motion can still violate the task limits.
3. **Check the chosen command.** V111 estimates the chance of an orientation error above 30° and a nominal 90% angular radius. A high warning can increase the next search by six review slots. The controller also requests faster RGB-D updates on eligible high-risk or recovered strokes. A displayed frequency is the requested rate. “At rest” indicates that only the usual observation between pushes is scheduled.

In the comparison films, the V111 card describes the **current** stroke. The lower “Risk reserve” caption explains why a warning on the **preceding** stroke changed the current budget. “Winner” means the angular model evaluated only the chosen command because the cost gap had settled the ranking. “Single” means only one finalist passed the drift check.

The two panels start from the same physical layout. Each controller then acts on its own observations. The examples compare whole executions, so an improvement cannot be assigned to one decision alone.

## Three matched outcomes

Seventeen of the 108 matched layouts passed only with V112 and six passed only with V46. The [selector](../rescue_render.py) ranks these groups separately. It favors executed recoveries, expanded searches triggered by a winner-only forecast, any remaining risk reserve, learned second strokes and changes to the second command. Case number and family break ties. Every executed recovery occurred on a layout where both arms failed. The third comparison therefore selects the biggest immediate improvement after a recovery, independent of the final outcome.

| Layout | V46 final error / peak drift | V112 final error / peak drift | Files |
|---|---:|---:|---|
| West 006 | 74.72 / <0.01 mm | **2.49 / 11.94 mm** | [Film](../reference/rescue/action-pair.mp4) · [Measurements](../reference/rescue/action-pair.json) |
| High 009 | **9.39 / 18.05 mm** | 8.37 / 21.31 mm | [Film](../reference/rescue/regression-pair.mp4) · [Measurements](../reference/rescue/regression-pair.json) |
| High 010 | 6.06 / 20.10 mm | 3.29 / 22.75 mm | [Film](../reference/rescue/retry-pair.mp4) · [Measurements](../reference/rescue/retry-pair.json) |

### West 006 · A warning after the ranking was settled

[![Matched West 006 execution](../reference/rescue/action-pair.png)](../reference/rescue/action-pair.mp4)

V46 stopped after push two with 74.72 mm left to travel. It could find no next stroke within the predicted drift limit. V112 chose a learned second push and finished it 70.25 mm away. In V112 the cost gap was large enough to settle that choice before computing angular costs. The model still checked the winner and reported a 30.33° radius.

That warning expanded the third search to 42 slots. The next stroke cut the target miss to 10.23 mm, almost entirely lateral. Another winner-only forecast gave a 32.05° radius. The fourth search had only 35 candidates, so all 35 entered review even though the limit was 42. The final push reduced the error to 2.49 mm.

### High 009 · A placement lost on the last push

[![Matched High 009 execution](../reference/rescue/regression-pair.png)](../reference/rescue/regression-pair.mp4)

V46 completed the task in three pushes. V112's fourth push left 19.77 mm of lateral error. On the fifth push the planner forecast a peak displacement of 19.995 mm, almost exactly the limit. The display rounds that value to 20.00 mm. The measured displacement crossed 20 mm at tick 2,863 (11.93 seconds) and reached 21.31 mm. The target finished inside the goal, but the earlier excursion still counted.

### High 010 · A short push worked locally and the trial still failed

[![Short recovery on High 010](../reference/rescue/retry-pair.png)](../reference/rescue/retry-pair.mp4)

All six original V112 finalists for the second push predicted more than 20 mm of peak drift. The best of those predictions was 21.56 mm. The short retry retained 16 of 225 candidates. The executed push cut the target error from 111.79 to 85.76 mm and the recorded peak drift was still under 0.001 mm.

Two more pushes brought the target to 3.29 mm from the goal. On the fourth push V112 forecast just 8.04 mm of peak drift. The actual displacement crossed the limit at 9.32 seconds and reached 22.75 mm. V46 had already exceeded the same limit. Both failed.

The comparison includes the largest of the four immediate decreases below. The V112 recovery search found a feasible short stroke in each of these four trials. None of those strokes secured a joint success.

| Layout | Retry push | Error before | Error after | Immediate improvement | Final error / peak drift |
|---|---:|---:|---:|---:|---:|
| [High 010](../reference/rescue/paired/high/full-010.json) | 2 | 111.79 mm | 85.76 mm | 26.02 mm | 3.29 / 22.75 mm |
| [High 013](../reference/rescue/paired/high/full-013.json) | 5 | 40.47 mm | 39.30 mm | 1.17 mm | 39.30 / 17.34 mm |
| [East 013](../reference/rescue/paired/east/full-013.json) | 5 | 63.40 mm | 57.22 mm | 6.17 mm | 57.22 / 19.64 mm |
| [East 026](../reference/rescue/paired/east/full-026.json) | 5 | 29.28 mm | 27.15 mm | 2.14 mm | 27.15 / 17.67 mm |

Improvements use unrounded distances.

## Four live studio recordings

We chose case 000 before running each family. The films combine a 15 fps studio view with the latest overhead image, target distance, lateral error and largest neighbor displacement so far. The distance plot includes a separate V46 run of the same layout. The last studio image stays visible for three seconds with the terminal measurements.

| Layout | V46 error / peak | V112 error / peak | Push two | Studio frames | Files |
|---|---:|---:|---|---:|---|
| Low 000 | **6.33 / 6.88 mm** | **6.05 / 17.48 mm** | 71.8% · Learned | 80 | [Film](../reference/rescue/low-pair.mp4) · [Poster](../reference/rescue/low-pair.png) |
| High 000 | **7.63 / 16.12 mm** | **8.65 / 16.63 mm** | 72.6% · Conventional | 119 | [Film](../reference/rescue/high-pair.mp4) · [Poster](../reference/rescue/high-pair.png) |
| West 000 | 7.82 / 20.07 mm | 3.39 / 32.87 mm | 72.1% · Conventional | 81 | [Film](../reference/rescue/west-pair.mp4) · [Poster](../reference/rescue/west-pair.png) |
| East 000 | **7.05 / 17.85 mm** | **6.02 / 17.11 mm** | 72.5% · Learned | 197 | [Film](../reference/rescue/east-pair.mp4) · [Poster](../reference/rescue/east-pair.png) |

- [Low 000](../reference/rescue/paired/low/full-000.json). The support score just cleared the 71.0% cutoff. Eleven of the 16 generated strokes survived screening. The learned push took the target from 86.48 mm away to 6.05 mm and used 17.48 mm of the neighbor budget.
- [High 000](../reference/rescue/paired/high/full-000.json). The second push had one feasible option. Its 33.97° angular radius triggered six extra review slots for the next push. Franka kept 42 of 97 candidates on that search and cut the miss from 18.45 to 8.65 mm.
- [West 000](../reference/rescue/paired/west/full-000.json). Both arms reached the target region. The peak drift forecast on push two was 5.90 mm for V46 and 6.22 mm for V112. Both exceeded the 20 mm limit, so both trials failed. V112 first crossed the limit at 4.10 seconds.
- [East 000](../reference/rescue/paired/east/full-000.json). The learned second push moved the red neighbor while leaving the target 93.43 mm away. Three target strokes then reduced the miss to 41.37, 16.99 and 6.02 mm.

## Replay checks

For the three comparisons Isaac Sim 6.2.0-rc.14 restored the measured joint positions and three object poses without advancing physics. Each controller shares the same 240 Hz trial clock. The renderer took one sample every eight ticks plus the last recorded state. Once an arm stops, its view stays still. Each film holds two decisions for an extra 1.5 seconds each, then holds the result for three seconds. The table lists the maximum tool center point discrepancy across both views.

| Film | V46 views | V112 views | Maximum discrepancy | Held ticks | Encoded frames |
|---|---:|---:|---:|---|---:|
| West 006 | 160 | 316 | 0.04752 mm | 896 and 1,528 | 496 |
| High 009 | 239 | 394 | 0.05247 mm | 896 and 1,536 | 574 |
| High 010 | 239 | 316 | 0.04905 mm | 896 and 2,152 | 496 |

The comparison films run at 1920 × 1080 and 30 fps. Their JSON records link the source trajectories, learned checkpoints, camera sequences, posters and movies by checksum. [Tests](../tests/test_rescue_video.py) check selection, confirm the primary search failed before retrying and reject a command with altered coordinates. All seven published streams passed full decoding.

## Reproduce the films

Run the following commands from the repository root. Selection needs only the paired archive and Python dependencies. Rendering uses the Isaac Sim launcher. Encoding requires FFmpeg with libx264. Use fresh output directories for each run.

```powershell
$root = 'reference/rescue'
$work = 'runs/v112-comparisons'
$sim = 'C:/omninverse/python.bat'
foreach ($direction in 'gain','loss','retry') {
    python rescue_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u rescue_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $direction" }
    python -m tools.rescue_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original studio JPEGs are temporary. The four compressed films and measured trajectories are archived. To record a new first trial in each family, run these commands. Fresh executions can produce different measurements.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v112-studio'
$model = 'reference/rescue/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u rescue_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.rescue_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
