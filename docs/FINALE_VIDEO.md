# V120 · How Franka plans the finish

[Paired results](FINALE_RESULTS.md) · [Terminal training](FINALE_VALUE.md) · [Controller](FINALE_CONTROL.md) · [Angular model](FINALE_WORLD.md) · [Trial selector](../finale_render.py) · [Studio encoder](../tools/finale_video.py) · [Replay encoder](../tools/finale_replay_video.py)

The yellow target must finish within 10 mm of the goal. Each neighbor must stay within 20 mm of its start at every physics tick. Franka has five pushes including the probe. V116 is on the left and V120 is on the right. The policies start from identical layouts and act on their own RGB-D observations.

## What the numbers mean

- **Two-push queue.** Before push four, V120 can evaluate contact sequences for the last two pushes. The arm executes the first command, observes the scene and plans again. The caption on a fifth push says whether that new command matches the earlier proposal.
- **Pass estimate and goal excess.** These predictions use the first commanded stroke and the remaining budget. The expected excess measures how far the final target lies outside the 10 mm goal disk. The trace underneath shows the actual distance to the center of the disk.
- **Tilt score.** A warning score from zero to one changes the candidate cost. A score of 0.15 or higher requests faster RGB-D feedback. This score has a different meaning from the estimated probability of angular error above 30° shown on the studio recordings.
- **Action changes.** When a caption says that removing a cost changes a command, the comparison holds the feasible queues fixed and removes only the return or tilt cost. That comparison concerns the first command. The experiment did not execute the alternative as part of that trajectory.

The white ring shows the goal. Arrows indicate intended contact strokes. The status bars track issued commands. The two arms share the same 240 Hz clock, with the earlier finisher held at its final recorded state.

## Three comparisons selected from 108 pairs

V120 alone passed 12 pairs and V116 alone passed four. The [selector](../finale_render.py) chooses one from each group. It favors a two-command plan at push four, then any command affected by removing the tilt or return cost, an executed fifth push and a joint search. Ties follow case number and family order.

For the third film, the selector excludes those two examples and inspects 52 other layouts with an executed fourth push. It prioritizes a two-command plan, a revised fifth command, a change in the fourth command under a cost ablation, then the largest reduction in target error from before push four to the final state. The filename keeps the earlier `retry` slot. Its subject here is replanning after completing the first part of a two-push queue.

| Layout | V116 error / peak drift | V120 error / peak drift | Files |
|---|---:|---:|---|
| West 001 | 11.99 / 17.83 mm | **7.22 / 15.67 mm** | [Film](../reference/finale/action-pair.mp4) · [Measurements](../reference/finale/action-pair.json) |
| Low 005 | **7.90 / 13.35 mm** | 23.59 / 30.18 mm | [Film](../reference/finale/regression-pair.mp4) · [Measurements](../reference/finale/regression-pair.json) |
| East 022 | 13.18 / 21.55 mm | 15.12 / 25.93 mm | [Film](../reference/finale/retry-pair.mp4) · [Measurements](../reference/finale/retry-pair.json) |

### West 001 · Moving a neighbor before the final contact

[![Franka moves the red neighbor before the final target push](../reference/finale/action-pair.png)](../reference/finale/action-pair.mp4)

The first three V120 pushes left 18.58 mm of target error and 15.67 mm of peak neighbor drift. For the fourth push, the controller proposed 20 continuations from five starting commands and checked two pairs in the final review. It selected a stroke toward the red neighbor. The immediate target error rose to 19.00 mm.

After observing the result, Franka moved the start of its planned fifth stroke by 8.60 mm and the end by 9.24 mm. The new target contact finished at 7.22 mm. V116 used its last two pushes directly on the target and finished at 11.99 mm. Both had different intermediate states. Removing either learned cost alone leaves the V120 command unchanged on this layout.

### Low 005 · The drift limit is lost before the joint search

[![The V120 arm stops after the third push](../reference/finale/regression-pair.png)](../reference/finale/regression-pair.mp4)

The first two pushes left about 65 mm of target error for both controllers. V116 moved the red neighbor next. V120 pushed the target and forecast 16.24 mm of peak drift. The measured peak reached 29.88 mm before lift, then 30.18 mm during release. V120 stopped after the RGB-D update. The arm never reached the fourth-push decision. V116 finished successfully in five pushes.

### East 022 · A revised fifth command cannot undo a breach

[![The controller changes the planned final command after pushing the red neighbor](../reference/finale/retry-pair.png)](../reference/finale/retry-pair.mp4)

Removing the tilt cost changed the third command in the fixed-pool comparison. Removing the return cost changed the fourth. At the start of push four, V120 had already used 19.12 mm of its 20 mm drift budget. It considered 12 follow-ups and selected a two-stroke plan starting with the red neighbor.

The neighbor tilted by 8.07° and drift reached 25.93 mm. After a new observation, Franka moved the start and end of the fifth stroke by 19.46 mm and 24.50 mm. The final target error fell from 27.47 to 15.12 mm. Both policies missed the goal and exceeded the drift limit. The fifth command can improve the final position, but a previous excursion still counts.

## Original studio recordings

The first layout in each family supplied the studio recording. The main image shows V120. The inset shows the most recent RGB-D frame. The distance plot includes a separate V116 execution on the same layout. Studio footage runs at 15 fps, with the last frame held for three more seconds.

| Layout | V116 error / peak (mm) | V120 error / peak (mm) | Pushes, V116 / V120 | Studio frames | Files |
|---|---:|---:|---:|---:|---|
| Low 000 | 7.46 / 20.01 | 3.03 / 13.85 | 3 / 4 | 158 | [Film](../reference/finale/low-pair.mp4) · [Poster](../reference/finale/low-pair.png) |
| High 000 | 5.62 / 11.17 | 5.66 / 11.11 | 3 / 3 | 119 | [Film](../reference/finale/high-pair.mp4) · [Poster](../reference/finale/high-pair.png) |
| West 000 | 3.47 / 10.74 | 2.34 / 13.11 | 4 / 4 | 158 | [Film](../reference/finale/west-pair.mp4) · [Poster](../reference/finale/west-pair.png) |
| East 000 | 18.04 / 26.07 | 9.21 / 14.81 | 2 / 2 | 80 | [Film](../reference/finale/east-pair.mp4) · [Poster](../reference/finale/east-pair.png) |

- [Low 000](../reference/finale/paired/low/full-000.json) shows why the two limits matter. V116 placed the target inside the disk but crossed 20 mm of neighbor drift. The V120 joint search selected one stroke for push four and finished with 13.85 mm of drift.
- [High 000](../reference/finale/paired/high/full-000.json) shows a tilt score of 0.222 before push two. The controller requested 30 Hz feedback. All three bodies stayed within 0.001° of vertical during that push.
- [West 000](../reference/finale/paired/west/full-000.json) came within 11.71 mm after push three. The fourth push reached 2.34 mm and raised peak drift from 4.93 to 13.11 mm.
- [East 000](../reference/finale/paired/east/full-000.json) finished after the second push. V120 had a 30.55° orientation radius before executing it and finished 9.21 mm from the goal. V116 exceeded the drift limit.

## Replay checks

For the three matched comparisons, Isaac Sim 6.2.0-rc.14 restored the measured joint positions and the poses of all three objects without advancing physics. The renderer sampled every eight physics ticks and included the final state. Each movie pauses for 1.5 seconds twice. The pauses mark the fourth and fifth pushes or the last two actions when the trial finishes early. The final result stays visible for three seconds. The maximum tool center point discrepancy uses the larger of the two camera runs.

| Layout | V116 views | V120 views | Maximum discrepancy | Held ticks | Encoded frames |
|---|---:|---:|---:|---|---:|
| West 001 | 389 | 390 | 0.06114 mm | 2,128 and 2,744 | 570 |
| Low 005 | 392 | 238 | 0.04547 mm | 896 and 1,520 | 572 |
| East 022 | 393 | 394 | 0.06107 mm | 2,160 and 2,768 | 574 |

The comparison films use 1920 × 1080 pixels at 30 fps. The JSON manifests include SHA-256 checksums of the measurements, camera sequences, model checkpoints, posters and movies. The [tests](../tests/test_finale_video.py) verify selection, stroke provenance, warning provenance, lift cadence and the distinction between a primary search and a retry. All seven films passed full decoding.

## Reproduce the films

Run the following commands from the repository root. Selection needs only the paired archive and Python dependencies. Rendering uses the Isaac Sim launcher. Encoding requires FFmpeg with libx264. Use fresh output directories for each run.

```powershell
$root = 'reference/finale'
$work = 'runs/v120-comparisons'
$sim = 'C:/omninverse/python.bat'
foreach ($direction in 'gain','loss','retry') {
    python finale_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u finale_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $direction" }
    python -m tools.finale_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original studio JPEGs are temporary. The four compressed films and measured trajectories are archived. To record a new first trial in each family, run these commands. Fresh executions can produce different measurements.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v120-studio'
$model = 'reference/rescue/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u finale_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.finale_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
