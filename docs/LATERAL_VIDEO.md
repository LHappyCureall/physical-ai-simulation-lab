# V96 · What changes when Franka pushes sideways?

[Choose a comparison](../lateral_render.py) · [Render paired states](../tools/lateral_replay_video.py) · [Compose the studio footage](../tools/lateral_video.py) · [Independent tests](LATERAL_RESULTS.md)

A pass requires the yellow target to finish within **10 mm** of the ring center while both neighbors stay within **20 mm** of their starting centers throughout the trial. The lateral meter measures the target's perpendicular distance from the line joining its starting center to the goal. The dot moves left or right relative to the direction of travel and saturates at 40 mm. The number shows the full magnitude. The colored band extends 10 mm to either side of the line. Entering the band leaves the along-track error and neighbor drift to check.

## Two matched outcomes

| Layout | V46 error / peak drift | V96 error / peak drift | Files |
|---|---:|---:|---|
| West 002 | 11.96 / 8.05 mm | **9.29 / 17.93 mm** | [Film](../reference/lateral/action-pair.mp4) · [Poster](../reference/lateral/action-pair.png) · [Evidence](../reference/lateral/action-pair.json) |
| High 011 | **4.89 / 16.73 mm** | 4.36 / 31.31 mm | [Film](../reference/lateral/regression-pair.mp4) · [Poster](../reference/lateral/regression-pair.png) · [Evidence](../reference/lateral/regression-pair.json) |

The [selector](../lateral_render.py) inspected 108 matched starts. V96 alone passed on 12 layouts. V46 alone passed on seven. The selector picks one example from each group. It prefers an executed side proposal, then a change to the first command after scoring, then a reviewed side proposal. Ties use increasing layout ID and Low, High, West, East order. These films illustrate outcomes selected after testing. The [complete panel](../reference/lateral/scores/paired.json) supplies success rates.

### West 002 · Correcting a 40 mm offset

After push two, [V46](../reference/lateral/paired/west/v46-002.json) was 40.15 mm off the line and [V96](../reference/lateral/paired/west/full-002.json) was 40.25 mm off it. The next V46 stroke left 11.96 mm of total error and no admissible contact. V96 used two lateral candidates from the larger search, followed by one conventional push.

| V96 stroke | V93 predicted lateral magnitude | Measured lateral magnitude | Distance remaining | Peak drift so far |
|---|---:|---:|---:|---:|
| 3 · side | 11.03 mm | 10.48 mm | 24.65 mm | 8.96 mm |
| 4 · side | 7.78 mm | 10.91 mm | 11.31 mm | 14.99 mm |
| 5 · conventional | 7.47 mm | 9.29 mm | 9.29 mm | 17.93 mm |

Push three brought the target almost 30 mm closer to the line. Push four actually increased the lateral offset by 0.43 mm while reducing the remaining distance by 13.35 mm. The final placement passed by 0.71 mm.

### High 011 · Reaching the ring after a drift breach

The controllers had already diverged on push two. The [baseline](../reference/lateral/paired/high/v46-011.json) ended that stroke 32.59 mm to the left of its line. The [challenger](../reference/lateral/paired/high/full-011.json) ended 22.82 mm to the right. Both used the shared opening policy with separate observations and physical execution. Their states at the first side decision differed substantially.

V96's third push crossed the line and left 16.09 mm of lateral error. Push four brought that down to 3.94 mm and placed the target 4.36 mm from the goal. The contact solver had forecast a peak displacement of 14.05 mm. At physics tick 2,218, about 9.24 seconds into the trial, the red neighbor exceeded 20 mm. It reached 31.31 mm. V46 finished 0.54 mm farther from the goal and kept peak drift below 17 mm.

Both films show V94 proposals chosen on pushes three and four. Reverting to the original costs **on the expanded pools** preserves every first command in these two V96 trials. The new candidate family was used. The films cannot attribute the outcomes to improved learned ranking. V93's lateral magnitude and the solver's total distance come from different estimates and can disagree.

## Four original studio recordings

The first V96 execution of each family in the paired panel was recorded live at 15 fps. Each 1600 × 900 film presents the synchronized studio view, most recent RGB-D observation, measured target motion and goal-distance trace against a separate V46 execution. The inset displays the predicted lateral magnitude and, when evaluated, the V95 probability of an orientation error above 30°. The final card holds for three seconds.

| Layout | V46 error / peak drift | V96 error / peak drift | Studio frames | Files |
|---|---:|---:|---:|---|
| Low 000 | **8.77 / 12.44 mm** | **8.48 / 12.58 mm** | 119 | [Film](../reference/lateral/low-pair.mp4) · [Poster](../reference/lateral/low-pair.png) |
| High 000 | **6.18 / 12.63 mm** | **3.28 / 13.82 mm** | 158 | [Film](../reference/lateral/high-pair.mp4) · [Poster](../reference/lateral/high-pair.png) |
| West 000 | 18.03 / 25.92 mm | 14.93 / 31.53 mm | 80 | [Film](../reference/lateral/west-pair.mp4) · [Poster](../reference/lateral/west-pair.png) |
| East 000 | 28.84 / 19.02 mm | 50.75 / 75.92 mm | 119 | [Film](../reference/lateral/east-pair.mp4) · [Poster](../reference/lateral/east-pair.png) |

**High 000** shows a strong fourth push, reducing lateral error from 35.68 mm to 1.71 mm. **West 000** exceeded the drift limit on push two, before the lateral planner could act. **East 000** illustrates a larger forecasting failure. The third push targeted a neighbor with predicted peak drift of 18.52 mm and measured drift of 75.92 mm. The [world model](LATERAL_WORLD.md) estimates angular uncertainty on the target. Its output alone cannot certify a neighbor's displacement.

## Replay checks

The two comparison films use the Isaac Sim 6.2.0-rc.14 renderer to show recorded states. No physics ticks advanced during playback. At each sample we restored the Franka joint positions and all three object poses. The replay checked the restored transforms, joint positions and tool center point against the measured trajectory. The table gives the worst discrepancy at the tool center point across both arms.

| Film | V46 views | V96 views | Maximum error | Held ticks | Encoded frames |
|---|---:|---:|---:|---|---:|
| West 002 | 239 | 394 | 0.04613 mm | 1,528 and 2,160 | 574 |
| High 011 | 316 | 316 | 0.05045 mm | 1,520 and 2,152 | 496 |

Each comparison uses 1920 × 1080 frames at 30 fps. The renderer samples every eighth tick on the shared 240 Hz clock and includes each arm's final state. The view freezes once that arm stops. Both films add 1.5 seconds at each indicated decision and three seconds at the end. File hashes in the evidence JSON cover the recordings, model checkpoints, restored camera sequences, exported film and poster. All six MP4 streams passed full decoding. [Unit tests](../tests/test_lateral_video.py) check the lateral sign convention, selection order and evidence for the chosen commands.

## Reproduce the films

Run the following commands from the repository root. Selection needs only the paired archive and Python dependencies. Rendering uses the Isaac Sim launcher. Encoding requires FFmpeg with libx264. Use fresh output directories for each run.

```powershell
$root = 'reference/lateral'
$work = 'runs/v96-comparisons'
$sim = 'C:/omninverse/python.bat'
foreach ($direction in 'gain','loss') {
    python lateral_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u lateral_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $direction" }
    python -m tools.lateral_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original studio JPEGs are temporary. The four compressed films and measured trajectories are archived. To record a new first trial in each family, run these commands. Fresh executions can produce different measurements.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v96-studio'
$model = 'reference/lateral/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u lateral_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.lateral_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
