# V88 · What does a lower drift score buy?

[Selection and checks](../recovery_render.py) · [Paired captions](../tools/recovery_replay_video.py) · [Original camera overlays](../tools/recovery_video.py) · [Study](RECOVERY_RESULTS.md)

The [V88 experiment](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html#recovery) includes a win and a loss chosen by a fixed rule from the 108 matched layouts. Five layouts passed only under V88. Nineteen passed only under V46. Both examples use all five pushes on each side. No object received a paddle impulse during the probe descent in either example. Values in the outcome tables are final target error / peak neighbor displacement, in millimeters.

| Layout | V46 | V88 | Files |
|---|---:|---:|---|
| Low 009 · gain | 10.67 / 23.12 | **5.91 / 14.38** | [Film](../reference/recovery/action-pair.mp4) · [Poster](../reference/recovery/action-pair.png) · [Evidence](../reference/recovery/action-pair.json) |
| High 012 · loss | **9.17 / 18.53** | 13.20 / 18.12 | [Film](../reference/recovery/regression-pair.mp4) · [Poster](../reference/recovery/regression-pair.png) · [Evidence](../reference/recovery/regression-pair.json) |

## Low 009 · Making room before the last push

[Franka with V88](../reference/recovery/paired/low/full-009.json) chose one of the five new approaches on push two. Its risk score was 0.008. Dropping the safety penalty alone would have kept this command. The yellow target then lay 59.12 mm from the goal, against 45.42 mm for [V46](../reference/recovery/paired/low/v46-009.json).

On push three the paddle delivered 0.188 N·s to the red neighbor. It moved 12.87 mm from its pre-stroke center, and the target ended up farther from the goal at 67.78 mm. After push four the two target errors were close, 30.12 mm for V88 and 29.89 mm for V46. Their peak drifts were 12.65 and 15.96 mm. The fifth push was decisive. V46 crossed the 20 mm limit at tick 2859 and missed the target tolerance by 0.67 mm. V88 met both limits.

## High 012 · A safer estimate still leaves too far to go

On the second push, removing just the V85 safety cost from [the V88 candidate set](../reference/recovery/paired/high/full-012.json) would have changed the selected stroke. The higher-risk option scored 0.143. The chosen one scored 0.006. The latter started about 12.07 mm away from the other proposed start. The alternative was never dispatched in this trial. This comparison shows why the decision changed, but it cannot tell us how the other stroke would have ended.

Franka then chose one of five recovery proposals on push three. After push four, the target was still 18.25 mm away. The estimate of residual error after the following push was 10.56 mm using the predicted pose and 10.92 mm using the next observation. The closest feasible forecast on push five gave a final error of 14.08 mm. The actual error was 13.20 mm. [V46](../reference/recovery/paired/high/v46-012.json) passed with 9.17 mm. Both arms kept their neighbors inside the limit.

## Original side-camera films

The four camera streams were recorded during the first scheduled full-controller run of each family. The baseline curves use separately executed V46 trajectories for those same initial layouts. Each original frame is used once, and a three-second final summary is appended.

| Layout | V46 | V88 | Live frames | Files |
|---|---:|---:|---:|---|
| Low 000 | 18.81 / 16.28 | 3.95 / 21.39 | 158 | [Film](../reference/recovery/low-pair.mp4) · [Poster](../reference/recovery/low-pair.png) |
| High 000 | **7.29 / 18.46** | **8.18 / 18.41** | 196 | [Film](../reference/recovery/high-pair.mp4) · [Poster](../reference/recovery/high-pair.png) |
| West 000 | 27.54 / 10.90 | 17.88 / 13.97 | 197 | [Film](../reference/recovery/west-pair.mp4) · [Poster](../reference/recovery/west-pair.png) |
| East 000 | **7.96 / 17.75** | **7.28 / 17.89** | 196 | [Film](../reference/recovery/east-pair.mp4) · [Poster](../reference/recovery/east-pair.png) |

Low 000 illustrates why a good target position is insufficient. V88 finished inside 4 mm on the fourth push but had already exceeded drift tolerance. High 000 and East 000 show both controllers passing. West 000 shows how both can respect the drift limit yet run out of pushes before reaching the goal.

## Recording checks

Isaac Sim 6.2.0-rc.14 rendered 1,572 sampled states across the two comparisons. Neither capture advanced the physics clock. The tool center stayed within the 0.10 mm replay tolerance at every sample. Each comparison contains 573 frames, runs for 19.1 seconds at 30 fps and uses a 1920 × 1080 canvas.

| Replay | V46 samples | V88 samples | Max tool error | Pause ticks | Poster tick |
|---|---:|---:|---:|---|---:|
| Low 009 | 393 | 393 | 0.06102 mm | 896 and 2768 | 2824 |
| High 012 | 393 | 393 | 0.05038 mm | 896 and 2768 | 2824 |

The encoder checks the selected recordings, camera tick sequence, camera file hashes and arm positions. The evidence files retain SHA-256 hashes of the source trials, films and posters. The four live films use 1600 × 900 at 15 fps. All six H.264 streams decoded to the end. Comparing each PNG to its decoded frame gave a mean absolute difference below 1.4 levels per RGB channel on a 0–255 scale.

## How to read these films

The yellow target has five pushes, including the probe, to finish within 10 mm of the goal in XY. Both neighbors must stay within 20 mm of their own initial centers at every 240 Hz physics tick. Peak drift includes approach, descent, contact, lift, parking and settling. Returning to the start does not erase an earlier breach.

**Selecting two illustrative outcomes.** The [selection program](../recovery_render.py) scans the 108 primary pairs in case order and keeps layouts where exactly one controller succeeds. For each direction we prefer, in the following order, trials without paddle contact on either probe descent, a changed second command when dropping the V85 safety cost alone, a later change when dropping the recovery cost alone, and longer sequences. For length we prefer both using all five pushes, then V88 using at least four, then any remaining pair. Ties go to the lowest case number followed by Low, High, West and East. The four original camera films each use layout 000, regardless of outcome.

**Reading the forecasts.** The V85 score concerns the risk of a neighbor exceeding the displacement limit during push two. It uses the post-probe observation, candidate command, physical hypotheses and estimated object properties. A higher score increases the penalty. The estimated reach in later steps comes from sampled approaches constrained by drift. The [rotation update](RECOVERY_WORLD.md) changes the estimated orientation of the settled target. All percentages or scores describe forecasts. The distance and drift graphs show measured motion.

**Reading the arrows.** Both sides use the same simulation clock. On High 012, the second-push inset compares the best feasible command without the safety score against the final winner. The dashed *Before* arrow shows the unexecuted alternative. The solid arrow shows the nominal selected stroke, which RGB-D tracking may adjust during contact. Both commands come from the same verified candidate set with the other costs fixed.

**Recorded-state replay.** Isaac Sim restores nine joint and finger coordinates and three object poses at every eighth recorded tick and the exact final tick. The shorter trial holds its final view. Every frame is checked against the recorded object and tool transforms. The sampling clock is 30 fps, with a 1.5-second pause at the start of each featured sweep and a three-second final hold. The first pause highlights push two. The second highlights the last change caused by the recovery cost, or the final push if there was no such change. The four original camera films instead use the 15 fps live side camera and the latest overhead RGB frame. Their final charts include the full V46 trace for the same layout.

## Reproduction

Use the [analysis environment](../requirements-world.txt), FFmpeg with libx264, Segoe UI plus Consolas or DejaVu fonts, and [Isaac Sim](PANDA.md). Choose unused capture and output directories. Selection and encoding use ordinary Python. The following command renders recorded states with zero new physics ticks.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'reference/recovery'
$work = 'runs/v88-replay-new'
foreach ($direction in 'gain','loss') {
    python recovery_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u recovery_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Rendering failed for $direction" }
    python -m tools.recovery_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original studio JPEG sequences are temporary. If retained, use `python -m tools.recovery_video ROOT low` on a working copy with the paired trials and `paired/low/frames/*.jpg`. The command refuses to replace archived films. To record fresh trials, which may yield different outcomes, run the following commands.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v88-studio-new'
$model = 'reference/recovery/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u recovery_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.recovery_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
