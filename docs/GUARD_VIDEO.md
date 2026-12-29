# V124 · Which early push gives Franka room to finish?

[All 108 trials](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#trials) · [Results](GUARD_RESULTS.md) · [Controller](GUARD_CONTROL.md) · [Learning](GUARD_LEARNING.md) · [Rotation](GUARD_WORLD.md) · [Selection code](../guard_render.py)

Watch [East 008](../reference/guard/action-pair.mp4) first. Both arms place the yellow target inside the white goal ring. Only one passes. The target must finish within **10 mm** of the center and neither neighbor may move more than **20 mm** from its start at any time. The full trial allows five pushes, including a probe.

V120 runs on the left and V124 on the right. Each begins from the same object poses, properties and goal, then acts on its own RGB-D observations. The plots show the measured distance to the goal and the largest neighbor displacement so far. Both use the same 240 Hz physics clock. The earlier finisher stays on screen at its last recorded pose.

## Reading an early decision

- **Solid green stroke** shows the command sent to Franka. The dashed orange stroke shows an alternative. *NO ACTOR* removes the preference learned from paired actions. *NO FEE* removes the entire early cost. Each comparison holds the feasible commands and other costs fixed. The dashed stroke was never executed in that trial. The endpoint shift is the larger of the two differences between corresponding start and end points.
- **Breach risk** estimates the chance of crossing 20 mm during the current stroke, including lift. **Peak forecast** estimates the largest displacement over that stroke. The **return** estimate includes later actions. The actor can favor an action whose estimated return is still negative.
- **Angular risk** estimates the chance that the V123 orientation forecast misses by more than 30°. The separate V120 tilt score affects ranking and can request more frequent feedback. The studio inset shows the latest RGB-D observation and records when the target is occluded.

## Four comparisons from 108 paired layouts

| Layout | V120 error / peak drift | V124 error / peak drift | Focus | Files |
|---|---:|---:|---|---|
| East 008 | 7.97 / 29.11 mm | **1.33 / 13.78 mm** | Push 2 | [Film](../reference/guard/action-pair.mp4) · [Measurements](../reference/guard/action-pair.json) |
| East 015 | **8.57 / 10.97 mm** | 25.70 / 15.41 mm | Push 3 | [Film](../reference/guard/regression-pair.mp4) · [Measurements](../reference/guard/regression-pair.json) |
| High 003 | 27.39 / 13.52 mm | 11.55 / 21.27 mm | Push 2 | [Film](../reference/guard/retry-pair.mp4) · [Measurements](../reference/guard/retry-pair.json) |
| High 001 | 20.29 / 16.57 mm | 34.68 / 52.54 mm | Push 4 | [Slow motion](../reference/guard/tip-pair.mp4) · [Measurements](../reference/guard/tip-pair.json) |

The selector took one of the 12 V124-only passes and one of the nine V120-only passes. Within each group it favors a changed second or third command when removing the actor, then a change when removing the full early cost, faster imaging and larger endpoint shifts. The third film uses the largest shift under actor removal among the 106 remaining layouts. Ties follow the full cost shift and peak drift prediction error, then case and family. The filenames retain the existing `action`, `regression` and `retry` slots. The fourth film was added after inspecting failures. It selects the largest V124 neighbor tilt across all 108 trials. These examples illustrate how choices differ. Use the [full study](GUARD_RESULTS.md) to compare success rates.

### East 008 · Moving a neighbor before the finish

[![A V124 detour and a direct comparison on East 008](../reference/guard/action-pair.png)](../reference/guard/action-pair.mp4)

At push two, removing the actor would shift a stroke endpoint by **39.91 mm**. Removing the whole early cost restores the selected command. Both controllers take detours and finish this push about 36 mm from the goal. On push three, V124 takes a second detour while V120 pushes directly.

On push four, V124 moves the red neighbor. The target still sits 32.55 mm from the goal. Franka then brings it to 1.33 mm while holding peak drift to 13.78 mm. V120 pushes the target on its final three contacts. It reaches the goal but crosses the drift limit on the fifth push. The peak rises to 29.11 mm.

### East 015 · A low-risk contact loses ground

[![The third V124 stroke changes while V120 closes the gap on East 015](../reference/guard/regression-pair.png)](../reference/guard/regression-pair.mp4)

V124 leads after push two with 45.31 mm left, compared with 62.34 mm for V120. On push three, removing either the actor or the full early cost would shift an endpoint by **80.25 mm**. V124 estimates a 0.68% breach risk for the selected stroke. Both neighbors barely move, but target error falls by only 4.67 mm.

V120 reaches 31.41 mm on push three, moves the red neighbor next and finishes inside both limits. V124 uses the last two actions on the target. Its fifth push leaves 25.70 mm of error. Neither arm exceeds the drift limit.

### High 003 · A different contact and a shared failure

[![Different second contacts on a high-friction layout](../reference/guard/retry-pair.png)](../reference/guard/retry-pair.mp4)

V124 pushes the target first after the probe. Its early forecast of 13.57 mm peak drift comes within 0.22 mm of the measurement. Removing the actor would favor a stroke toward the red neighbor and shift a paddle endpoint by **152.24 mm**, the largest difference among the remaining pairs. The measured neighbor drift is 13.79 mm.

After moving the red neighbor on push three, V124 takes a detour. Its verifier forecasts 14.56 mm of peak drift. The recorded peak reaches 21.27 mm. Franka stops at the next observation with 11.55 mm left. V120 stays within the drift limit throughout but finishes 27.39 mm from the goal.

### High 001 · The neighbor tips before Franka advances

[![The red neighbor turns onto its side during descent](../reference/guard/tip-pair.png)](../reference/guard/tip-pair.mp4)

At push four the controller directs Franka toward the red neighbor. Peak drift has reached 19.82 mm and the selected plan forecasts **19.86 mm**. The V120 tilt score is 0.608. The arm requests 30 Hz RGB-D feedback. The overlay tracks recorded physics states, including the interval when the camera cannot recover the neighbor pose. The map projects the local center plane of each tile onto the table. It shows the red tiles edge-on at 90°, while the camera view retains their thickness.

| Physics tick | Observation |
|---:|---|
| 2,107 | Drift crosses 20 mm while the paddle descends. |
| 2,138 | The red neighbor reaches **90.15°** of inclination. Peak drift so far is 40.76 mm. |
| 2,149 | The paddle starts its horizontal advance, eleven physics ticks after the maximum tilt. |
| 2,197 | The first contact feedback sample arrives. All ten samples during this stroke lack a complete red pose. |
| 2,259 | Peak drift reaches **52.54 mm** during lift. |
| 2,512 | The terminal RGB-D estimate still lacks the red pose. V124 stops without a fifth push. |

A [reconstruction of the forecast](GUARD_WORLD.md) using only information available before this stroke gives a V123 expected peak inclination of **72.32°** for the red neighbor and a 69.69% chance of reaching 45°. That probability did not directly veto the descent. The controller's separate tilt score and feedback rate are logged in the [plan](../reference/guard/paired/high/full-001.json).

V120 keeps both neighbors upright and within the drift limit but misses the goal. This case exposes a gap in the timing of feedback. A corrective rule that requires two visible samples cannot prevent a breach that happens before the first.

## Original studio recordings

The first layout from each family supplied a separate studio recording. The large image shows V124 during the measured simulation. A second trace shows V120 on the same layout. The [studio encoder](../tools/guard_video.py) adds the sensor inset, forecasts, timing and a three-second hold after the last frame. These films use 1600 × 900 pixels at 15 fps.

| Layout | V120 error / peak (mm) | V124 error / peak (mm) | Pushes, V120 / V124 | Recorded frames | Files |
|---|---:|---:|---:|---:|---|
| Low 000 | 12.00 / 15.74 | 14.36 / 15.14 | 5 / 5 | 196 | [Film](../reference/guard/low-pair.mp4) · [Poster](../reference/guard/low-pair.png) |
| High 000 | 3.11 / 8.59 | 30.86 / 8.56 | 3 / 4 | 158 | [Film](../reference/guard/high-pair.mp4) · [Poster](../reference/guard/high-pair.png) |
| West 000 | 3.79 / 10.49 | 7.20 / 11.73 | 3 / 3 | 119 | [Film](../reference/guard/west-pair.mp4) · [Poster](../reference/guard/west-pair.png) |
| East 000 | 33.40 / 21.49 | 13.20 / 27.37 | 5 / 4 | 159 | [Film](../reference/guard/east-pair.mp4) · [Poster](../reference/guard/east-pair.png) |

- [Low 000](../reference/guard/paired/low/full-000.json) uses three detours after the probe. The final push cuts the error by 19.51 mm and leaves both policies outside the goal.
- [High 000](../reference/guard/paired/high/full-000.json) stops after moving the red neighbor. The V124 planner finds no admissible fifth contact.
- [West 000](../reference/guard/paired/west/full-000.json) passes in three pushes with either policy. Removing the full early cost would change the final V124 stroke by 25.60 mm at one endpoint.
- [East 000](../reference/guard/paired/east/full-000.json) shows a late drift breach. The peak at the end of the V124 push phase reaches 26.39 mm and rises to 27.37 mm during lift.

## Replay checks

The four comparisons use the [replay encoder](../tools/guard_replay_video.py) and Isaac Sim 6.2.0-rc.14. The renderer restores joint angles and all three object poses from the measured trajectories. Physics stays paused during replay. The camera normally samples every eight physics ticks and includes the terminal state. In High 001 both views show every recorded state from tick 2,088 through 2,176. Playing those samples at 30 fps slows the event by 8× without pose interpolation. The first three films pause at pushes two and three, and High 001 pauses before contact and at peak tilt. Pauses last 1.5 seconds. Each film holds the result for three seconds. The table reports the larger of the two maximum tool center point discrepancies for each pair.

| Layout | V120 views | V124 views | Maximum discrepancy | Held ticks | Encoded frames |
|---|---:|---:|---:|---|---:|
| East 008 | 394 | 394 | 0.05227 mm | 896 and 1,536 | 574 |
| East 015 | 393 | 393 | 0.06145 mm | 896 and 1,528 | 573 |
| High 003 | 392 | 316 | 0.06158 mm | 896 and 1,520 | 572 |
| High 001 | 470 | 392 | 0.06078 mm | 2,088 and 2,138 | 650 |

The comparison films run at 1920 × 1080 pixels and 30 fps. Their JSON manifests include SHA-256 checksums of the measurements, camera sequences, model checkpoints, posters and movies. The [tests](../tests/test_guard_video.py) cover selection, command provenance, the camera clock and event timing. All eight movies passed full decoding.

## Reproduce the films

Run the following commands from the repository root. Selection needs only the paired archive and Python dependencies. Rendering uses the Isaac Sim launcher. Encoding requires FFmpeg with libx264. Use fresh output directories for each run.

```powershell
$root = 'reference/guard'
$work = 'runs/v124-comparisons'
$sim = 'C:/omninverse/python.bat'
foreach ($direction in 'gain','loss','retry','tip') {
    python guard_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u guard_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $direction" }
    python -m tools.guard_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original studio JPEGs are temporary. The four compressed films and measured trajectories are archived. To record a new first trial in each family, run these commands. Fresh executions can produce different measurements.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v124-studio'
$model = 'reference/rescue/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u guard_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.guard_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
