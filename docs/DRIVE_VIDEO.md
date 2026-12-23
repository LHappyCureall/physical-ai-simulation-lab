# V80 · Can the last push reach the goal?

[Evaluation](DRIVE_RESULTS.md) · [Travel model](../drive_lab/backward.py) · [Spin and contact](DRIVE_WORLD.md) · [Selection and evidence](../drive_render.py) · [Replay graphics](../tools/drive_replay_video.py) · [Side-camera graphics](../tools/drive_video.py)

The yellow target must finish within **10 mm** of the goal in XY. Neither neighbor may move more than **20 mm** from its settled starting center at any 240 Hz physics tick. Both controllers have five pushes, including the probe. Each table shows final target error / largest neighbor displacement in millimeters.

## A revised probe and an overoptimistic finish

In the [108 matched layouts](DRIVE_RESULTS.md), V80 gained 13 placements and lost 16 against V46. The first film met the highest selection priority. The second came from the next group. Both show five pushes on each side.

| Layout | V46 error / drift | V80 error / drift | Files |
|---|---:|---:|---|
| West 026 · gain | 43.86 / 16.57 | **8.59 / 16.94** | [Video](../reference/drive/action-pair.mp4) · [Poster](../reference/drive/action-pair.png) · [Evidence](../reference/drive/action-pair.json) |
| East 005 · loss | **6.03 / 14.05** | 15.59 / 19.10 | [Video](../reference/drive/regression-pair.mp4) · [Poster](../reference/drive/regression-pair.png) · [Evidence](../reference/drive/regression-pair.json) |

### West 026 · The difference starts on descent

[V46](../reference/drive/paired/west/v46-026.json) contacted the target at tick 214 during descent. Its unusually large simulated normal impulse on the target totaled 33.86 N·s on descent and 124.97 N·s across the entire probe. The target moved just 0.08 mm. These simulator readings cannot establish real hardware loads. [V80](../reference/drive/paired/west/full-026.json) changed the opening approach, raising its estimated gap from −0.23 to 9.67 mm. It registered zero descent impulse and moved the yellow target 43.83 mm with the probe.

The travel cost changed the fourth decision. Without that cost, queue 2 won and its first action aimed at the green neighbor. With it, queue 0 won and the arm advanced the yellow target. After that push V80 was 12.54 mm from the goal. Its final forecast was 9.65 mm and the recorded error was 8.59 mm. The very different opening probes prevent us from attributing this gain to the fourth decision alone.

### East 005 · The last push falls short

[V80](../reference/drive/paired/east/full-005.json) expected 13.66 mm of error after push four and 5.93 mm after its queued continuation. The fourth push left 16.65 mm of measured error with peak drift already at 19.06 mm. The optimistic travel estimate reached zero error on both the predicted pose and the next RGB-D observation. Yet even the closest of five feasible final candidates predicted 13.43 mm of error. The chosen candidate predicted 13.53 mm. Execution left the target 15.59 mm from the goal. [V46](../reference/drive/paired/east/v46-005.json) advanced from 11.17 to 6.03 mm on its last push.

V80 changed the base-cost winner on both final decisions. Removing only the travel cost or only the risk cost left both selected commands unchanged. This explains why the film shows revised commands while the individual cost checks report no change.

## Reading the forecasts

On pushes three and four V80 first predicts where the target and its neighbors will settle. On that predicted pose it considers seven directions, five contact offsets and four drive lengths to estimate how far the next push might advance the target. Only geometrically admissible directions contribute to this estimate.

* **After this push** gives the distance between the goal and the predicted target center after the selected command.
* **Estimated finish error** is an optimistic estimate based on the learned travel limit along each tested direction. It interpolates shorter displacements and allows discounted additional travel when two pushes remain. The evidence record also recomputes the estimate after push four using the next settled RGB-D observation with the earlier material estimates fixed.
* **Target error** and **peak drift** use the recorded motion. The final action gets a new observation, another search and a new physics check. A favorable travel estimate does not guarantee that any verified plan can reach the goal.

The opening probe uses an 8 mm estimated descent margin. Subsequent searches remove starts below a 6 mm margin where possible. If every proposed start fails, the planner retains the one with the largest gap. The recorded contact impulses determine whether a collision occurred on descent.

## How the replays are selected

The [selector](../drive_render.py) examines all 108 pairs and chooses one V80 gain and one V80 loss. It first considers pairs where both arms use all five pushes. Within that group it prefers examples in which removing just the travel cost or just the risk cost changes the V80 command on push four or five. Next it considers examples where V80 reaches push four, with the same preference. Any remaining discordant outcome qualifies last. Ties break by increasing case number and then Low, High, West, East.

The cost checks keep every candidate, predicted path, other cost and feasibility decision fixed. A ranking change cannot establish what a different action would have done. In the evidence files, `drive_selected` indicates that the issued command and target matched a regenerated travel proposal exactly. Other generators can offer the same command.

The two panels follow distinct executions with matching nominal initial poses, object properties and goal. White arrows represent nominal commands. A dashed arrow and the Before / Selected inset show a revised opening probe or a change from the cheapest feasible command by base cost to the full score winner. The inset includes all scoring effects together. RGB-D feedback can adjust the stroke during contact.

## Recorded-state replay checks

Isaac Sim reads nine joint and finger coordinates plus all three rigid poses at each sample. The renderer checks the tool center, transform readback and physics clock. Both panels use a shared timeline sampled every eight physics ticks including exact endpoints. The shorter execution holds its final pose. The curves include every physics tick. The film pauses for 1.5 seconds on each of the final two V80 pushes and holds the result for three seconds.

| Film | Pause ticks | Poster tick / frame | Rendered poses | Maximum tool error | Frames at 30 fps |
|---|---|---:|---:|---:|---:|
| West 026 | 2176 and 2792 | 2856 / 447 | 792 | 0.05419 mm | 576 · 19.20 s |
| East 005 | 2160 and 2776 | 2832 / 444 | 788 | 0.04575 mm | 574 · 19.13 s |

Both 1920 × 1080 H.264 replays decoded completely. The renderer checked 1,580 poses with zero additional physics ticks. SHA-256 checks covered the videos, posters, scans, trajectory files, plans, travel model and world model. The mean absolute difference between each decoded poster frame and the corresponding PNG was 1.23 and 1.25 intensity levels per channel on a 0–255 scale. Frame and tick numbers start at zero.

## Original side-camera recordings

The first scheduled V80 trial in each family is recorded during execution regardless of outcome. The side view and latest overhead RGB image show that run. A separate V46 run supplies the baseline trace. In the XY map, mint follows the yellow target, red follows the red neighbor, and blue follows the green neighbor. A three-second result hold follows the last 15 fps camera frame.

| Layout | V46 error / drift | V80 error / drift | Frames | Files |
|---|---:|---:|---:|---|
| Low 000 | 26.52 / 31.81 | 20.59 / 17.05 | 241 | [Video](../reference/drive/low-pair.mp4) · [Poster](../reference/drive/low-pair.png) |
| High 000 | **6.01 / 12.83** | **8.04 / 12.19** | 162 | [Video](../reference/drive/high-pair.mp4) · [Poster](../reference/drive/high-pair.png) |
| West 000 | 23.67 / 16.85 | 25.48 / 18.09 | 241 | [Video](../reference/drive/west-pair.mp4) · [Poster](../reference/drive/west-pair.png) |
| East 000 | 15.09 / 22.37 | **9.13 / 16.67** | 240 | [Video](../reference/drive/east-pair.mp4) · [Poster](../reference/drive/east-pair.png) |

[High 000](../reference/drive/paired/high/full-000.json) finishes within tolerance in three pushes. The other three runs use all five. On [Low 000](../reference/drive/paired/low/full-000.json), push four suggested a 9.35 mm finish but the final action forecast rose to 21.02 mm. [West 000](../reference/drive/paired/west/full-000.json) and [East 000](../reference/drive/paired/east/full-000.json) both had a zero optimistic residual on push four. The final verified action forecasts were 23.92 and 7.99 mm respectively. Only East reached the goal.

All four 1600 × 900 H.264 recordings decoded completely. Their frame counts matched the camera timestamps plus 45 final hold frames. In table order, posters correspond to frames 141, 101, 141 and 140. Each decoded frame differed from its PNG by less than 1.37 intensity levels per channel on average.

## Reproduction

Use the [analysis environment](../requirements-world.txt), FFmpeg with libx264, Segoe UI plus Consolas or DejaVu fonts, and the [local Isaac Sim launcher](PANDA.md). Run from the repository root with unused working directories. Selection and encoding run in ordinary Python. Isaac Sim renders the recorded poses.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'reference/drive'
$work = 'runs/v80-replay-new'
foreach ($direction in 'gain','loss') {
    python drive_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u drive_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Rendering failed for $direction" }
    python -m tools.drive_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original JPEG sequence is temporary. If retained, run `python -m tools.drive_video ROOT low` on a working copy containing the two trajectories, logs and corresponding `paired/low/frames/*.jpg`. The encoder declines to replace existing films or posters. The following commands capture fresh runs, which can produce different outcomes.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v80-studio-new'
$model = 'reference/drive/learning/round2/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u drive_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.drive_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
