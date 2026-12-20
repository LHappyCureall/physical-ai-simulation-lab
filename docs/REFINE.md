# V41–V42 · Can better forecasts help Franka finish a push?

[Replay training](REFINE_LEARNING.md) · [Scoring protocol](REFINE_PROTOCOL.md) · [Long-horizon rotation](REFINE_LONG.md) · [Controller](../refine_lab/planner.py) · [Results](../reference/refine/scores/)

**V42 passed 36 of 104 new layouts (34.6%).** We targeted at least 52 passes and a search p95 below 150 ms. Only the timing target was met, at **143.48 ms**. Compared with V38 on the same layouts, the new controller kept neighboring objects closer to their starts but reached the goal less often. We retain V38 as the reference controller.

![Paired joint outcomes, displacement, target errors and planning times](../reference/refine/franka.png)

## What happened in the last stroke?

| Recording | V38 final error | V42 final error | V42 peak neighbor motion |
|---|---:|---:|---:|
| [Low friction, pair 000](../reference/refine/low-pair.mp4) | 16.80 mm | 8.33 mm | 18.17 mm |
| [High friction, pair 000](../reference/refine/high-pair.mp4) | 17.72 mm | 4.14 mm | 19.32 mm |

We recorded the first layout in each friction group during the scored runs in Isaac Sim. The videos follow V42 and show the last acquired RGB-D view, measured errors, requested adjustments and the matched V38 distance trace. In both examples V42 recovered on the last push. In the high-friction case it started that push 11.98 mm from the goal. Both examples belong to the nine layouts where V42 alone passed.

Across the full study, the opposite outcome was more common. V38 alone passed 16 layouts. Both passed 27 and neither passed 52. The paired change was −6.7 percentage points (95% bootstrap interval −15.4 to +1.9, exact McNemar p = 0.230). The Wilson 95% interval for V42's pass rate was 26.2% to 44.2%.

## Matched results

Each trial allowed five pushes, including an initial probe. The target had to finish within 10 mm of the requested XY position. Both neighbors had to remain within 20 mm of their own reset positions at every 240 Hz sample. Each controller used a fresh RGB-D estimate after the robot parked and an aggregate hand impulse for the preceding stroke. The two groups share the geometry family used in earlier work. [The protocol](REFINE_PROTOCOL.md) describes layout separation, the recorded sensors and the paired uncertainty estimates.

| [Primary block](../reference/refine/scores/paired.json) | V38 | V42 Full |
|---|---:|---:|
| Joint passes, low friction | 26/52 | 21/52 |
| Joint passes, high friction | 17/52 | 15/52 |
| Target within tolerance | 60/104 | 39/104 |
| Neighbor violations | 34/104 | 16/104 |
| Mean final target error | 11.08 mm | 21.73 mm |
| Mean absolute lateral error | 7.82 mm | 10.64 mm |
| Mean absolute longitudinal error | 5.94 mm | 16.62 mm |
| Mean peak displacement | 19.92 mm | 16.63 mm |
| Searches | 411 | 356 |
| Search median / p95 / max | 104.70 / 147.11 / 177.69 ms | 106.35 / 143.48 / 247.76 ms |

Peak displacement fell by 3.29 mm (95% paired interval 1.73 to 5.11 mm). The mean absolute longitudinal error increased by 10.68 mm (6.98 to 14.78 mm) and mean absolute lateral error by 2.82 mm (0.95 to 4.82 mm). Checking only settled endpoints would have counted one extra V38 pass.

**What blocked the remaining 68 trials?** V42 missed only the goal in 52, exceeded only the displacement limit in three and failed both checks in 13. In 47 of those 52 goal-only failures, the target finished short along its original line of approach. Five of the 52 stopped when the planner found no verified sequence. The other 47 used every stroke.

We also checked the forecast in the last decision log of those 47 exhausted trials. In **42 of 47** the selected nominal endpoint was already outside the goal disk. Mean predicted distance was 25.85 mm and mean measured distance was 27.32 mm. Only five had predicted a hit. This retrospective check suggests testing earlier changes of approach that leave a reachable finish. It does not establish whether a different action could have solved each layout.

## V41 · Learning from failures

The [training set](REFINE_LEARNING.md) includes 420 executed post-probe strokes from 92 V40 layouts. A small network corrects the predicted translation and yaw of the target. Priority replay allocates more weight to failed attempts and difficult contacts. A second fit samples uniformly.

In the [transfer audit](../reference/refine/learning/transfer.json) we applied both frozen networks to the **same 411 V38 commands** from the new layouts. This isolates the quality of an endpoint forecast from the subsequent controller's choice of action.

| Mean error | Existing forecast | Uniform replay | Priority replay |
|---|---:|---:|---:|
| Target XY | 3.668 mm | 3.294 mm | 3.335 mm |
| Lateral | 2.272 mm | 2.166 mm | 2.191 mm |
| Target SO(3) | 5.267° | 4.948° | 4.954° |
| Target SO(3) after consecutive contact, 167 strokes | 4.500° | 4.160° | 4.242° |

Relative to the existing forecast, priority replay reduced mean XY error by 0.333 mm (95% interval 0.228 to 0.437 mm) and orientation error by 0.313° (0.167° to 0.453°). Uniform replay reduced XY error a further 0.041 mm (0.018 to 0.064 mm). See the [independent long-rollout study](REFINE_LONG.md) for the separate free-body experiments. These one-stroke estimates start from refreshed camera poses.

## V42 · From approach to fine adjustment

When more than 40 mm away with at least two strokes left, Franka compares one- and two-stroke approaches. A plan may push the target, take a detour or move the nearest obstacle once. At shorter distances or on the last stroke, the [planner](../refine_lab/planner.py) varies contact offset, push direction and travel around promising commands. It reruns the contact solver for every alternative. A finalist must respect the predicted displacement limit across five material hypotheses. The controller executes only the first stroke and then observes the scene again.

Full evaluated 9,315 extra finish candidates in 112 finish searches. Of 2,193 reviewed approaches and finishes, 1,672 passed the model's limit. Sixteen executed strokes still crossed the measured limit. The search timer includes model inference, physics and decision logging. Camera processing and joint motion are separate. Fifteen searches took at least 150 ms and two exceeded 200 ms. The layout bootstrap interval for p95 was 135.89 to 154.28 ms. This is a host measurement with both friction groups running concurrently.

The [visual servo](../refine_lab/servo.py) samples at 15 Hz in simulated time, starting 200 ms into a post-probe target push. It uses observed lateral motion to correct the path and can brake when the target approaches the goal or a neighbor approaches its displacement limit. Occlusion prevented target registration in 270 of 1,002 frames. The controller issued a nonzero adjustment in 227 of 304 sampled pushes. Registration and feedback computation had p95 26.75 ms, excluding rendering and pixel transfer. All 1,677 settled body poses were recovered. We retained two unconverged prediction ticks out of 5,108,880 for Full and six out of 6,209,760 for V38.

## Independent ablations

A [second block](../reference/refine/scores/ablate.json) used 12 different layouts, six in each friction group. These results do not enter the primary targets.

| Controller | Joint passes | Target hits | Violations | Mean miss | Search p95 |
|---|---:|---:|---:|---:|---:|
| Uniform replay | 6/12 | 6 | 2 | 21.78 mm | 223.13 ms |
| No within-push feedback | 5/12 | 5 | 2 | 18.67 mm | 235.81 ms |
| No extra finish candidates | 5/12 | 5 | 2 | 23.45 mm | 225.60 ms |
| Full | 6/12 | 6 | 4 | 16.48 mm | 182.53 ms |

Full gained and lost one pass relative to uniform replay. Enabling the visual servo gained two passes and lost one. Adding local finish search gained one pass. All three comparisons have only one to three discordant layouts, too few to establish a gain. Full exceeded the 150 ms p95 target in this smaller block. Controller order was fixed and host load varied, including concurrent offline verification during the ablations.

## Reproduction

Across both blocks the [audit](../reference/refine/scores/summary.json) counted 256 episodes and 1,167 executed pushes. We [replayed](../refine_lab/replay.py) all 1,237 planning calls and 1,321 within-push visual updates from sensor records. The replay checks the commands, candidate rankings and requested offsets. Wall times come from the original runs.

See [training](REFINE_LEARNING.md#reproduce) and [scoring](REFINE_PROTOCOL.md#verification) for dependency and audit instructions. The reported runs used Isaac Sim 6.2.0-rc.14 with CPU PhysX and an RTX 4090 for rendering. A preliminary paired run with three renders per image returned stale views for both policies, including a parked observation that still showed the paddle over the object. We discarded that incomplete run in full and repeated both groups with six renders, the same scheduled resets and unchanged weights.

To collect fresh trials, use the local Panda setup from [V36](REACH.md), set ISAAC_SIM_ROOT and choose a new directory. The two video commands use FFmpeg with libx264 and the studio frames from the new capture.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = "$PWD/runs/refine-robot-new"
New-Item -ItemType Directory -Path $dest -ErrorAction Stop
New-Item -ItemType Directory -Path "$dest/learning"
foreach ($weights in 'weights.npz','uniform.npz') {
    Copy-Item -LiteralPath "$PWD/reference/refine/learning/$weights" -Destination "$dest/learning"
}
foreach ($block in 'paired','ablate') {
    foreach ($split in 'low','high') {
        $extra = if ($block -eq 'paired') { '--studio' } else { '--ablate' }
        & $kit -B -u "$PWD/refine_franka.py" --out "$dest/$block/$split" --model "$dest/learning/weights.npz" --split $split --renders 6 $extra
        if ($LASTEXITCODE) { throw "Capture failed in $block/$split" }
    }
}
python -m refine_lab.learn_transfer $dest --publish
python -m refine_lab.score $dest --publish
python -m refine_lab.replay $dest --workers 3
python -m refine_lab.figure $dest
python -m tools.refine_video $dest "$dest/paired/low" low
python -m tools.refine_video $dest "$dest/paired/high" high
```
